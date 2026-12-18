//! Identifier mangling (design §4.2).
//!
//! The entry symbol is always `axk_<name>`; every other emitted identifier starts with a
//! lowercase letter followed by a digit (`b3_x`, `p0_n`, `s1_tile`, `l2_hist`, `e4_`), which
//! no C++, CUDA or NVRTC-predeclared name does. A kernel named `expf`, `min` or `template`,
//! or a local named `int` or `threadIdx`, therefore compiles.

/// Replace every character that is not ASCII alphanumeric or `_` with `_`.
fn sanitize(name: &str) -> String {
    name.chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '_' { c } else { '_' })
        .collect()
}

/// The `extern "C"` entry symbol for kernel `name`.
pub fn entry_point(name: &str) -> String {
    format!("axk_{}", sanitize(name))
}

/// A local binding: `b<id>_<name>`.
pub fn local(id: u32, name: &str) -> String {
    format!("b{id}_{}", sanitize(name))
}

/// A kernel parameter: `p<position>_<name>`.
pub fn param(position: u32, name: &str) -> String {
    format!("p{position}_{}", sanitize(name))
}

/// A shared-array pointer: `s<id>_<name>`.
pub fn shared(id: u32, name: &str) -> String {
    format!("s{id}_{}", sanitize(name))
}

/// A local array: `l<id>_<name>`.
pub fn local_array(id: u32, name: &str) -> String {
    format!("l{id}_{}", sanitize(name))
}

/// The hoisted loop end of the `for` whose induction binding has this id: `e<id>_`.
pub fn loop_end(induction_id: u32) -> String {
    format!("e{induction_id}_")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn entry_is_prefixed() {
        assert_eq!(entry_point("expf"), "axk_expf");
        assert_eq!(entry_point("tem plate"), "axk_tem_plate");
    }

    #[test]
    fn every_local_name_starts_letter_digit() {
        for n in [local(3, "int"), param(0, "threadIdx"), shared(1, "tile"), local_array(2, "h"), loop_end(4)] {
            let b: Vec<char> = n.chars().collect();
            assert!(b[0].is_ascii_lowercase() && b[1].is_ascii_digit(), "{n}");
        }
    }

    #[test]
    fn non_ascii_replaced() {
        assert_eq!(local(1, "naïve"), "b1_na_ve");
    }
}
