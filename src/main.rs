mod gguf;

fn main() {
    let _ = mlx_rs::Array::from_slice(&[1.0f32, 2.0, 3.0], &[3]);
    println!("mlx-rs linked OK");
}
