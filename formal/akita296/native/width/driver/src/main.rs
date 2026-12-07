fn main() {
    for count in 0..=24 {
        println!("{}", draw_width::width(std::hint::black_box(count)));
    }
}
