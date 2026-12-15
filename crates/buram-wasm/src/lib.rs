use wasm_bindgen::prelude::*;

#[wasm_bindgen]
pub fn version() -> String {
    buram_core::VERSION.to_string()
}
