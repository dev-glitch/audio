use crate::inference::YamnetModel;

#[cfg(feature = "rknn")]
use crate::rknn_runtime::RKNNRuntime;

pub enum ModelRuntime {
    Onnx(YamnetModel),
    #[cfg(feature = "rknn")]
    Rknn(RKNNRuntime),
}

impl ModelRuntime {
    pub fn backend_name(&self) -> &'static str {
        match self {
            ModelRuntime::Onnx(_) => "onnx",
            #[cfg(feature = "rknn")]
            ModelRuntime::Rknn(_) => "rknn",
        }
    }

    pub fn has_embeddings(&self) -> bool {
        match self {
            ModelRuntime::Onnx(model) => model.has_embeddings(),
            #[cfg(feature = "rknn")]
            ModelRuntime::Rknn(_) => false,
        }
    }

    pub fn describe_io(&self) -> String {
        match self {
            ModelRuntime::Onnx(model) => model.describe_io(),
            #[cfg(feature = "rknn")]
            ModelRuntime::Rknn(_) => {
                "RKNN backend: spectrogram input [1,96,64], scores output [1,521]".to_string()
            }
        }
    }
}
