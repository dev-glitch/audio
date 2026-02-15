//! RKNN NPU Runtime for Orange Pi 5 Pro
//! FFI bindings to RKNN Toolkit2 C API for hardware-accelerated inference.

// Newbie note: Import a name so this file can refer to it directly.
use anyhow::{Context, Result};
// Newbie note: Import a name so this file can refer to it directly.
use std::os::raw::{c_char, c_int, c_uint, c_void};
// Newbie note: Import a name so this file can refer to it directly.
use std::path::Path;

// Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
#[link(name = "rknnrt")]
// Newbie note: Start a new block for: extern "C".
extern "C" {
    // Newbie note: Declare a function/method that performs a specific task.
    fn rknn_init(
        // Newbie note: Execute this statement: model: *mut rknn_context,
        model: *mut rknn_context,
        // Newbie note: Execute this statement: model_data: *const c_void,
        model_data: *const c_void,
        // Newbie note: Execute this statement: model_size: c_uint,
        model_size: c_uint,
        // Newbie note: Execute this statement: flag: c_uint,
        flag: c_uint,
        // Newbie note: Execute this statement: extend: *mut rknn_init_extend,
        extend: *mut rknn_init_extend,
    // Newbie note: Execute this statement: ) -> c_int;
    ) -> c_int;

    // Newbie note: Declare a function/method that performs a specific task.
    fn rknn_destroy(ctx: rknn_context) -> c_int;

    // Newbie note: Declare a function/method that performs a specific task.
    fn rknn_set_core_mask(ctx: rknn_context, core_mask: rknn_core_mask) -> c_int;

    // Newbie note: Declare a function/method that performs a specific task.
    fn rknn_inputs_set(ctx: rknn_context, n_inputs: c_uint, inputs: *const rknn_input) -> c_int;

    // Newbie note: Declare a function/method that performs a specific task.
    fn rknn_run(ctx: rknn_context, extend: *mut rknn_run_extend) -> c_int;

    // Newbie note: Declare a function/method that performs a specific task.
    fn rknn_outputs_get(
        // Newbie note: Execute this statement: ctx: rknn_context,
        ctx: rknn_context,
        // Newbie note: Execute this statement: n_outputs: c_uint,
        n_outputs: c_uint,
        // Newbie note: Execute this statement: outputs: *mut rknn_output,
        outputs: *mut rknn_output,
        // Newbie note: Execute this statement: extend: *mut rknn_output_extend,
        extend: *mut rknn_output_extend,
    // Newbie note: Execute this statement: ) -> c_int;
    ) -> c_int;

    // Newbie note: Declare a function/method that performs a specific task.
    fn rknn_outputs_release(ctx: rknn_context, n_outputs: c_uint, outputs: *mut rknn_output)
    // Newbie note: Execute this statement: -> c_int;
    -> c_int;
// Newbie note: End the current block of code.
}

// Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
#[allow(non_camel_case_types)]
// Newbie note: Create a type alias to make this type usage clearer.
type rknn_context = u64;

// Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
#[allow(non_camel_case_types)]
// Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
#[allow(dead_code)]
// Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
#[repr(C)]
// Newbie note: Declare an enum so code can choose from named variants.
enum rknn_core_mask {
    // Newbie note: Execute this statement: RKNN_NPU_CORE_AUTO = 0,
    RKNN_NPU_CORE_AUTO = 0,
    // Newbie note: Execute this statement: RKNN_NPU_CORE_0 = 1,
    RKNN_NPU_CORE_0 = 1,
    // Newbie note: Execute this statement: RKNN_NPU_CORE_1 = 2,
    RKNN_NPU_CORE_1 = 2,
    // Newbie note: Execute this statement: RKNN_NPU_CORE_2 = 4,
    RKNN_NPU_CORE_2 = 4,
    // Newbie note: Execute this statement: RKNN_NPU_CORE_0_1 = Self::RKNN_NPU_CORE_0 as isize | Self::RKNN_NPU_CORE_1 as isize,
    RKNN_NPU_CORE_0_1 = Self::RKNN_NPU_CORE_0 as isize | Self::RKNN_NPU_CORE_1 as isize,
    // Newbie note: Execute this statement: RKNN_NPU_CORE_0_1_2 =
    RKNN_NPU_CORE_0_1_2 =
        // Newbie note: Define trait requirements for this generic type parameter.
        Self::RKNN_NPU_CORE_0 as isize | Self::RKNN_NPU_CORE_1 as isize | Self::RKNN_NPU_CORE_2 as isize,
// Newbie note: End the current block of code.
}

// Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
#[allow(non_camel_case_types)]
// Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
#[repr(C)]
// Newbie note: Declare a struct (a custom data type with named fields).
struct rknn_init_extend {
    // Newbie note: Execute this statement: ctx_name: [c_char; 32],
    ctx_name: [c_char; 32],
    // Newbie note: Execute this statement: real_model: *const c_void,
    real_model: *const c_void,
    // Newbie note: Execute this statement: real_model_size: c_uint,
    real_model_size: c_uint,
    // Newbie note: Execute this statement: reserved: [c_char; 120],
    reserved: [c_char; 120],
// Newbie note: End the current block of code.
}

// Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
#[allow(non_camel_case_types)]
// Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
#[repr(C)]
// Newbie note: Declare a struct (a custom data type with named fields).
struct rknn_run_extend {
    // Newbie note: Execute this statement: frame_id: u64,
    frame_id: u64,
    // Newbie note: Execute this statement: non_block: c_int,
    non_block: c_int,
    // Newbie note: Execute this statement: timeout_ms: c_int,
    timeout_ms: c_int,
    // Newbie note: Execute this statement: fence_fd: c_int,
    fence_fd: c_int,
// Newbie note: End the current block of code.
}

// Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
#[allow(non_camel_case_types)]
// Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
#[repr(C)]
// Newbie note: Declare a struct (a custom data type with named fields).
struct rknn_input {
    // Newbie note: Execute this statement: index: c_uint,
    index: c_uint,
    // Newbie note: Execute this statement: buf: *mut c_void,
    buf: *mut c_void,
    // Newbie note: Execute this statement: size: c_uint,
    size: c_uint,
    // Newbie note: Execute this statement: pass_through: c_int,
    pass_through: c_int,
    // Newbie note: Execute this statement: type_: c_int,
    type_: c_int,
    // Newbie note: Execute this statement: fmt: c_int,
    fmt: c_int,
// Newbie note: End the current block of code.
}

// Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
#[allow(non_camel_case_types)]
// Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
#[repr(C)]
// Newbie note: Declare a struct (a custom data type with named fields).
struct rknn_output {
    // Newbie note: Execute this statement: want_float: c_int,
    want_float: c_int,
    // Newbie note: Execute this statement: is_prealloc: c_int,
    is_prealloc: c_int,
    // Newbie note: Execute this statement: index: c_uint,
    index: c_uint,
    // Newbie note: Execute this statement: buf: *mut c_void,
    buf: *mut c_void,
    // Newbie note: Execute this statement: size: c_uint,
    size: c_uint,
// Newbie note: End the current block of code.
}

// Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
#[allow(non_camel_case_types)]
// Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
#[repr(C)]
// Newbie note: Declare a struct (a custom data type with named fields).
struct rknn_output_extend {
    // Newbie note: Execute this statement: frame_id: u64,
    frame_id: u64,
// Newbie note: End the current block of code.
}

// Newbie note: Declare a struct (a custom data type with named fields).
struct OutputReleaseGuard {
    // Newbie note: Execute this statement: context: rknn_context,
    context: rknn_context,
    // Newbie note: Execute this statement: outputs: *mut rknn_output,
    outputs: *mut rknn_output,
    // Newbie note: Execute this statement: output_count: c_uint,
    output_count: c_uint,
    // Newbie note: Execute this statement: active: bool,
    active: bool,
// Newbie note: End the current block of code.
}

// Newbie note: Start an implementation block that adds methods to a type.
impl OutputReleaseGuard {
    // Newbie note: Declare a function/method that performs a specific task.
    fn new(context: rknn_context, outputs: &mut [rknn_output]) -> Self {
        // Newbie note: Start a new block for: Self.
        Self {
            // Newbie note: Execute this statement: context,
            context,
            // Newbie note: Execute this statement: outputs: outputs.as_mut_ptr(),
            outputs: outputs.as_mut_ptr(),
            // Newbie note: Execute this statement: output_count: outputs.len() as c_uint,
            output_count: outputs.len() as c_uint,
            // Newbie note: Execute this statement: active: true,
            active: true,
        // Newbie note: End the current block of code.
        }
    // Newbie note: End the current block of code.
    }
// Newbie note: End the current block of code.
}

// Newbie note: Start an implementation block that adds methods to a type.
impl Drop for OutputReleaseGuard {
    // Newbie note: Declare a function/method that performs a specific task.
    fn drop(&mut self) {
        // Newbie note: Check a condition and run this block only when it is true.
        if self.active {
            // Safety: `outputs` is owned by caller slice and stays valid while guard is alive.
            // Newbie note: Start a new block for: unsafe.
            unsafe {
                // Newbie note: Execute this statement: rknn_outputs_release(self.context, self.output_count, self.outputs);
                rknn_outputs_release(self.context, self.output_count, self.outputs);
            // Newbie note: End the current block of code.
            }
        // Newbie note: End the current block of code.
        }
    // Newbie note: End the current block of code.
    }
// Newbie note: End the current block of code.
}

// Newbie note: Declare a public struct (a custom data type with named fields).
pub struct RKNNRuntime {
    // Newbie note: Execute this statement: context: rknn_context,
    context: rknn_context,
    // Newbie note: Execute this statement: input_buffer: Vec<f32>,
    input_buffer: Vec<f32>,
    // Newbie note: Execute this statement: scores_buffer: Vec<f32>,
    scores_buffer: Vec<f32>,
    // Newbie note: Execute this statement: outputs: Vec<rknn_output>,
    outputs: Vec<rknn_output>,
// Newbie note: End the current block of code.
}

// Newbie note: Start an implementation block that adds methods to a type.
impl RKNNRuntime {
    // Newbie note: Declare a public function/method that other modules can call.
    pub fn new<P: AsRef<Path>>(model_path: P) -> Result<Self> {
        // Newbie note: Create a local variable for temporary data.
        let model_data =
            // Newbie note: Execute this statement: std::fs::read(model_path.as_ref()).context("Failed to read RKNN model file")?;
            std::fs::read(model_path.as_ref()).context("Failed to read RKNN model file")?;

        // Newbie note: Create a mutable local variable that can be updated later.
        let mut context: rknn_context = 0;
        // Safety: FFI call with pointers into stable buffers for call duration.
        // Newbie note: Create a local variable for temporary data.
        let ret = unsafe {
            // Newbie note: Execute this statement: rknn_init(
            rknn_init(
                // Newbie note: Execute this statement: &mut context,
                &mut context,
                // Newbie note: Execute this statement: model_data.as_ptr() as *const c_void,
                model_data.as_ptr() as *const c_void,
                // Newbie note: Execute this statement: model_data.len() as c_uint,
                model_data.len() as c_uint,
                // Newbie note: Execute this statement: 0,
                0,
                // Newbie note: Execute this statement: std::ptr::null_mut(),
                std::ptr::null_mut(),
            // Newbie note: Close this grouped expression or argument list.
            )
        // Newbie note: End the current block and complete this statement.
        };

        // Newbie note: Check a condition and run this block only when it is true.
        if ret != 0 {
            // Newbie note: Execute this statement: anyhow::bail!("Failed to initialize RKNN context: error code {}", ret);
            anyhow::bail!("Failed to initialize RKNN context: error code {}", ret);
        // Newbie note: End the current block of code.
        }

        // Safety: valid RKNN context returned by rknn_init.
        // Newbie note: Create a local variable for temporary data.
        let ret = unsafe { rknn_set_core_mask(context, rknn_core_mask::RKNN_NPU_CORE_0_1_2) };
        // Newbie note: Check a condition and run this block only when it is true.
        if ret != 0 {
            // Newbie note: Execute this statement: eprintln!("Warning: Failed to set NPU core mask (error: {})", ret);
            eprintln!("Warning: Failed to set NPU core mask (error: {})", ret);
        // Newbie note: End the current block of code.
        }

        // Newbie note: Create a local variable for temporary data.
        let outputs = vec![rknn_output {
            // Newbie note: Execute this statement: want_float: 1,
            want_float: 1,
            // Newbie note: Execute this statement: is_prealloc: 0,
            is_prealloc: 0,
            // Newbie note: Execute this statement: index: 0,
            index: 0,
            // Newbie note: Execute this statement: buf: std::ptr::null_mut(),
            buf: std::ptr::null_mut(),
            // Newbie note: Execute this statement: size: 0,
            size: 0,
        // Newbie note: Execute this statement: }];
        }];

        // Newbie note: Start a new block for: Ok(RKNNRuntime.
        Ok(RKNNRuntime {
            // Newbie note: Execute this statement: context,
            context,
            // Newbie note: Execute this statement: input_buffer: vec![0.0; 96 * 64],
            input_buffer: vec![0.0; 96 * 64],
            // Newbie note: Execute this statement: scores_buffer: Vec::with_capacity(521),
            scores_buffer: Vec::with_capacity(521),
            // Newbie note: Execute this statement: outputs,
            outputs,
        // Newbie note: Execute this statement: })
        })
    // Newbie note: End the current block of code.
    }

    // Newbie note: Declare a public function/method that other modules can call.
    pub fn predict(&mut self, spectrogram: &[f32]) -> Result<&[f32]> {
        // Newbie note: Check a condition and run this block only when it is true.
        if spectrogram.len() != self.input_buffer.len() {
            // Newbie note: Execute this statement: anyhow::bail!(
            anyhow::bail!(
                // Newbie note: Execute this statement: "Invalid spectrogram size: expected {}, got {}",
                "Invalid spectrogram size: expected {}, got {}",
                // Newbie note: Execute this statement: self.input_buffer.len(),
                self.input_buffer.len(),
                // Newbie note: Execute this statement: spectrogram.len()
                spectrogram.len()
            // Newbie note: Execute this statement: );
            );
        // Newbie note: End the current block of code.
        }

        // Newbie note: Execute this statement: self.input_buffer.copy_from_slice(spectrogram);
        self.input_buffer.copy_from_slice(spectrogram);

        // Newbie note: Create a local variable for temporary data.
        let input = rknn_input {
            // Newbie note: Execute this statement: index: 0,
            index: 0,
            // Newbie note: Execute this statement: buf: self.input_buffer.as_mut_ptr() as *mut c_void,
            buf: self.input_buffer.as_mut_ptr() as *mut c_void,
            // Newbie note: Execute this statement: size: (self.input_buffer.len() * std::mem::size_of::<f32>()) as c_uint,
            size: (self.input_buffer.len() * std::mem::size_of::<f32>()) as c_uint,
            // Newbie note: Execute this statement: pass_through: 0,
            pass_through: 0,
            // Newbie note: Execute this statement: type_: 1, // RKNN_TENSOR_FLOAT32
            type_: 1, // RKNN_TENSOR_FLOAT32
            // Newbie note: Execute this statement: fmt: 0,   // RKNN_TENSOR_NHWC
            fmt: 0,   // RKNN_TENSOR_NHWC
        // Newbie note: End the current block and complete this statement.
        };

        // Safety: context and input pointer are valid for call duration.
        // Newbie note: Create a local variable for temporary data.
        let ret = unsafe { rknn_inputs_set(self.context, 1, &input) };
        // Newbie note: Check a condition and run this block only when it is true.
        if ret != 0 {
            // Newbie note: Execute this statement: anyhow::bail!("Failed to set inputs: error code {}", ret);
            anyhow::bail!("Failed to set inputs: error code {}", ret);
        // Newbie note: End the current block of code.
        }

        // Safety: valid context, synchronous call.
        // Newbie note: Create a local variable for temporary data.
        let ret = unsafe { rknn_run(self.context, std::ptr::null_mut()) };
        // Newbie note: Check a condition and run this block only when it is true.
        if ret != 0 {
            // Newbie note: Execute this statement: anyhow::bail!("Failed to run inference: error code {}", ret);
            anyhow::bail!("Failed to run inference: error code {}", ret);
        // Newbie note: End the current block of code.
        }

        // Newbie note: Loop over values and run this code for each one.
        for (idx, out) in self.outputs.iter_mut().enumerate() {
            // Newbie note: Execute this statement: out.want_float = 1;
            out.want_float = 1;
            // Newbie note: Execute this statement: out.is_prealloc = 0;
            out.is_prealloc = 0;
            // Newbie note: Execute this statement: out.index = idx as c_uint;
            out.index = idx as c_uint;
            // Newbie note: Execute this statement: out.buf = std::ptr::null_mut();
            out.buf = std::ptr::null_mut();
            // Newbie note: Execute this statement: out.size = 0;
            out.size = 0;
        // Newbie note: End the current block of code.
        }

        // Safety: outputs buffer is valid and mutable for call duration.
        // Newbie note: Create a local variable for temporary data.
        let ret = unsafe {
            // Newbie note: Execute this statement: rknn_outputs_get(
            rknn_outputs_get(
                // Newbie note: Execute this statement: self.context,
                self.context,
                // Newbie note: Execute this statement: self.outputs.len() as c_uint,
                self.outputs.len() as c_uint,
                // Newbie note: Execute this statement: self.outputs.as_mut_ptr(),
                self.outputs.as_mut_ptr(),
                // Newbie note: Execute this statement: std::ptr::null_mut(),
                std::ptr::null_mut(),
            // Newbie note: Close this grouped expression or argument list.
            )
        // Newbie note: End the current block and complete this statement.
        };
        // Newbie note: Check a condition and run this block only when it is true.
        if ret != 0 {
            // Newbie note: Execute this statement: anyhow::bail!("Failed to get outputs: error code {}", ret);
            anyhow::bail!("Failed to get outputs: error code {}", ret);
        // Newbie note: End the current block of code.
        }
        // Newbie note: Create a local variable for temporary data.
        let _guard = OutputReleaseGuard::new(self.context, &mut self.outputs);

        // Newbie note: Create a local variable for temporary data.
        let out = &self.outputs[0];
        // Newbie note: Check a condition and run this block only when it is true.
        if out.buf.is_null() {
            // Newbie note: Execute this statement: anyhow::bail!("RKNN output buffer is null");
            anyhow::bail!("RKNN output buffer is null");
        // Newbie note: End the current block of code.
        }
        // Newbie note: Create a local variable for temporary data.
        let byte_len = out.size as usize;
        // Newbie note: Check a condition and run this block only when it is true.
        if byte_len == 0 {
            // Newbie note: Execute this statement: anyhow::bail!("RKNN output buffer has zero bytes");
            anyhow::bail!("RKNN output buffer has zero bytes");
        // Newbie note: End the current block of code.
        }
        // Newbie note: Check a condition and run this block only when it is true.
        if !byte_len.is_multiple_of(std::mem::size_of::<f32>()) {
            // Newbie note: Execute this statement: anyhow::bail!("RKNN output byte size {} is not aligned to f32", byte_len);
            anyhow::bail!("RKNN output byte size {} is not aligned to f32", byte_len);
        // Newbie note: End the current block of code.
        }
        // Newbie note: Create a local variable for temporary data.
        let score_len = byte_len / std::mem::size_of::<f32>();

        // Newbie note: Execute this statement: self.scores_buffer.clear();
        self.scores_buffer.clear();
        // Safety: output ptr and len were validated above; guard keeps output allocated until copy finishes.
        // Newbie note: Create a local variable for temporary data.
        let scores_slice = unsafe { std::slice::from_raw_parts(out.buf as *const f32, score_len) };
        // Newbie note: Execute this statement: self.scores_buffer.extend_from_slice(scores_slice);
        self.scores_buffer.extend_from_slice(scores_slice);

        // Newbie note: Execute this statement: Ok(&self.scores_buffer)
        Ok(&self.scores_buffer)
    // Newbie note: End the current block of code.
    }
// Newbie note: End the current block of code.
}

// Newbie note: Start an implementation block that adds methods to a type.
impl Drop for RKNNRuntime {
    // Newbie note: Declare a function/method that performs a specific task.
    fn drop(&mut self) {
        // Safety: context is owned by this instance and destroyed once on drop.
        // Newbie note: Start a new block for: unsafe.
        unsafe {
            // Newbie note: Execute this statement: rknn_destroy(self.context);
            rknn_destroy(self.context);
        // Newbie note: End the current block of code.
        }
    // Newbie note: End the current block of code.
    }
// Newbie note: End the current block of code.
}

// Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
#[cfg(test)]
// Newbie note: Declare an internal module for organizing related code.
mod tests {
    // Newbie note: Import a name so this file can refer to it directly.
    use super::*;

    // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
    #[test]
    // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
    #[ignore] // Only runs on Orange Pi with RKNN runtime installed
    // Newbie note: Declare a function/method that performs a specific task.
    fn test_rknn_inference() {
        // Newbie note: Create a mutable local variable that can be updated later.
        let mut runtime = RKNNRuntime::new("../yamnet.rknn").expect("Failed to load model");
        // Newbie note: Create a local variable for temporary data.
        let dummy_input = vec![0.0f32; 96 * 64];
        // Newbie note: Create a local variable for temporary data.
        let scores = runtime.predict(&dummy_input).expect("Inference failed");
        // Newbie note: Assert a condition in tests; execution fails if it is not true.
        assert_eq!(scores.len(), 521);
    // Newbie note: End the current block of code.
    }
// Newbie note: End the current block of code.
}
