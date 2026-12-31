//! Pinned canonical STQ codebook table rows (`beamivalice/sushi@0a692570` `src/trellis_spec.zig`).

use super::{Pair1Row, Spec1Row};

pub(super) const SPEC1_W15_ROWS: [Spec1Row; 57] = [
    Spec1Row { mult: 0x84d1_cf89, mask: 0x8fe0_8947 }, // n16
    Spec1Row { mult: 0x84c1_cf49, mask: 0x8fe4_8a47 }, // n18
    Spec1Row { mult: 0x84d1_cfe9, mask: 0x8fe0_8a47 }, // n20
    Spec1Row { mult: 0x84d1_cfc9, mask: 0x8ff0_8b67 }, // n22
    Spec1Row { mult: 0x84c1_cf49, mask: 0x8fe0_8b47 }, // n24
    Spec1Row { mult: 0x84c1_cf99, mask: 0x8fa0_8b66 }, // n26
    Spec1Row { mult: 0x862c_1d37, mask: 0x8ff2_8c50 }, // n28
    Spec1Row { mult: 0x8464_1fb7, mask: 0x8fa0_8c40 }, // n30
    Spec1Row { mult: 0x846c_1fa7, mask: 0x8fe0_8c80 }, // n32
    Spec1Row { mult: 0x844c_1fd7, mask: 0x8ffe_8c98 }, // n34
    Spec1Row { mult: 0x846c_1fa7, mask: 0x8ffe_8d10 }, // n36
    Spec1Row { mult: 0x845c_1f77, mask: 0x8ffa_8e10 }, // n38
    Spec1Row { mult: 0x843c_1fa7, mask: 0x8ffe_8e40 }, // n40
    Spec1Row { mult: 0x843c_1fa7, mask: 0x8ffe_8e40 }, // n42
    Spec1Row { mult: 0x842c_1fc7, mask: 0x8fff_8f00 }, // n44
    Spec1Row { mult: 0x843c_1fb7, mask: 0x8ffe_8f10 }, // n46
    Spec1Row { mult: 0x8418_1fb5, mask: 0x8fe0_8f80 }, // n48
    Spec1Row { mult: 0x8408_1f75, mask: 0x8ffa_8f72 }, // n50
    Spec1Row { mult: 0x8408_1f75, mask: 0x8fd6_8fd0 }, // n52
    Spec1Row { mult: 0x8424_1f27, mask: 0x8ffc_8fc0 }, // n54
    Spec1Row { mult: 0x8408_1f73, mask: 0x8fe0_8f80 }, // n56
    Spec1Row { mult: 0x8408_1f75, mask: 0x8fbe_8ff0 }, // n58
    Spec1Row { mult: 0x3fed_4cef, mask: 0x8fe0_8fe0 }, // n60
    Spec1Row { mult: 0x3fed_4cef, mask: 0x8fc1_8ff2 }, // n62
    Spec1Row { mult: 0x3fed_4cef, mask: 0x8ff0_8ff0 }, // n64
    Spec1Row { mult: 0x3fed_4cef, mask: 0x8fe2_8ff0 }, // n66
    Spec1Row { mult: 0x3fed_4cef, mask: 0x8fe0_8fe0 }, // n68
    Spec1Row { mult: 0x8008_1b7b, mask: 0x8ff0_8fc8 }, // n70
    Spec1Row { mult: 0x8008_1b7b, mask: 0x8ff4_8fc0 }, // n72
    Spec1Row { mult: 0x4000_36cb, mask: 0x8f44_8fff }, // n74
    Spec1Row { mult: 0x4000_36cb, mask: 0x8fe4_8fff }, // n76
    Spec1Row { mult: 0x4000_36cb, mask: 0x8f44_8ff9 }, // n78
    Spec1Row { mult: 0x8000_387b, mask: 0x8fe0_8ff7 }, // n80
    Spec1Row { mult: 0x8000_387b, mask: 0x8fc0_8fee }, // n82
    Spec1Row { mult: 0x8000_3779, mask: 0x8fe8_8ffe }, // n84
    Spec1Row { mult: 0x8000_3779, mask: 0x8fc8_8ffc }, // n86
    Spec1Row { mult: 0x8000_3779, mask: 0x8fca_8ffc }, // n88
    Spec1Row { mult: 0x8000_3779, mask: 0x8fcc_8ffe }, // n90
    Spec1Row { mult: 0x8000_3879, mask: 0x8ffc_8fef }, // n92
    Spec1Row { mult: 0x5000_3851, mask: 0x8ff9_8fff }, // n94
    Spec1Row { mult: 0xd000_3751, mask: 0x8ff9_8fff }, // n96
    Spec1Row { mult: 0x5000_3851, mask: 0x8ff9_8ff6 }, // n98
    Spec1Row { mult: 0xd000_3931, mask: 0x8ff9_8fff }, // n100
    Spec1Row { mult: 0xd000_3931, mask: 0x8ff9_8ffa }, // n102
    Spec1Row { mult: 0xd000_3931, mask: 0x8ff4_8ffa }, // n104
    Spec1Row { mult: 0x3000_31b1, mask: 0x8ffb_8ffc }, // n106
    Spec1Row { mult: 0x3000_31b1, mask: 0x8ffa_8ffe }, // n108
    Spec1Row { mult: 0x3000_31b1, mask: 0x8ffb_8ffc }, // n110
    Spec1Row { mult: 0xc000_31f1, mask: 0x8ffe_8ffa }, // n112
    Spec1Row { mult: 0x4000_31f1, mask: 0x8ffe_8ffe }, // n114
    Spec1Row { mult: 0x4000_31f1, mask: 0x8ffe_8ffe }, // n116
    Spec1Row { mult: 0x4000_3931, mask: 0x8ffc_8ffc }, // n118
    Spec1Row { mult: 0x4000_3931, mask: 0x8ffc_8ffc }, // n120
    Spec1Row { mult: 0x4000_3931, mask: 0x8ff8_8ffe }, // n122
    Spec1Row { mult: 0x4000_3931, mask: 0x8ff8_8ffc }, // n124
    Spec1Row { mult: 0x8000_3811, mask: 0x8ffc_8ffc }, // n126
    Spec1Row { mult: 0x8000_3811, mask: 0x8ffc_8ffc }, // n128
];

pub(super) const SPEC1_W16_ROWS: [Spec1Row; 57] = [
    Spec1Row { mult: 0x8485_1707, mask: 0x8ffe_8ad0 }, // n16
    Spec1Row { mult: 0x7b7f_1635, mask: 0x8ffe_8bd0 }, // n18
    Spec1Row { mult: 0x79a0_e3c5, mask: 0x8ffe_8ac0 }, // n20
    Spec1Row { mult: 0x899d_2319, mask: 0x8ffe_8bd8 }, // n22
    Spec1Row { mult: 0x862d_1c19, mask: 0x8fee_8c30 }, // n24
    Spec1Row { mult: 0x862d_1d37, mask: 0x8fee_8c30 }, // n26
    Spec1Row { mult: 0x862d_1d37, mask: 0x8ffe_8c10 }, // n28
    Spec1Row { mult: 0x842f_1f37, mask: 0x8ffc_8d10 }, // n30
    Spec1Row { mult: 0x840f_1f67, mask: 0x8ffc_8d10 }, // n32
    Spec1Row { mult: 0x844f_1f77, mask: 0x8ffe_8d40 }, // n34
    Spec1Row { mult: 0x840d_1f37, mask: 0x8ffe_8e10 }, // n36
    Spec1Row { mult: 0x8409_1f33, mask: 0x8fe8_8e00 }, // n38
    Spec1Row { mult: 0x844d_1f77, mask: 0x8fe0_8e00 }, // n40
    Spec1Row { mult: 0x843c_1fa7, mask: 0x8ffe_8e40 }, // n42
    Spec1Row { mult: 0x844c_1f7f, mask: 0x8ffc_8f02 }, // n44
    Spec1Row { mult: 0x841c_1fb9, mask: 0x8fe8_8f04 }, // n46
    Spec1Row { mult: 0x842c_1fc7, mask: 0x8ffe_8fd0 }, // n48
    Spec1Row { mult: 0x83fc_1fa3, mask: 0x8ffe_8fd0 }, // n50
    Spec1Row { mult: 0x83fc_1fa3, mask: 0x8ffe_8fc1 }, // n52
    Spec1Row { mult: 0x83fc_1fa3, mask: 0x8ffe_8fd0 }, // n54
    Spec1Row { mult: 0x83fc_1fa3, mask: 0x8fee_8fc0 }, // n56
    Spec1Row { mult: 0x8406_1f77, mask: 0x8fd0_8f80 }, // n58
    Spec1Row { mult: 0x8408_1f6f, mask: 0x8ffe_8fc0 }, // n60
    Spec1Row { mult: 0x8408_1f25, mask: 0x8ffe_8fe0 }, // n62
    Spec1Row { mult: 0x83f8_1f6f, mask: 0x8ff4_8fc0 }, // n64
    Spec1Row { mult: 0x83f8_1f6f, mask: 0x8ff6_8fe0 }, // n66
    Spec1Row { mult: 0x83f8_1f6f, mask: 0x8fee_8fe0 }, // n68
    Spec1Row { mult: 0x7e2b_eff9, mask: 0x8fe1_8fe6 }, // n70
    Spec1Row { mult: 0x8408_1f91, mask: 0x8ffe_8fd4 }, // n72
    Spec1Row { mult: 0x8008_1e93, mask: 0x8fea_8ff0 }, // n74
    Spec1Row { mult: 0x8408_1fb7, mask: 0x8ff2_8ffd }, // n76
    Spec1Row { mult: 0x8406_9f27, mask: 0x8fe4_8fd0 }, // n78
    Spec1Row { mult: 0x8004_0719, mask: 0x8ff0_8ff8 }, // n80
    Spec1Row { mult: 0xd000_1bcf, mask: 0x8ffa_8ffc }, // n82
    Spec1Row { mult: 0xd000_1bcf, mask: 0x8ff6_8ffc }, // n84
    Spec1Row { mult: 0xb000_1bef, mask: 0x8fde_8ff6 }, // n86
    Spec1Row { mult: 0x8000_1b61, mask: 0x8ffe_8ffd }, // n88
    Spec1Row { mult: 0x8000_1b9f, mask: 0x8ffe_8ff0 }, // n90
    Spec1Row { mult: 0x8000_1bcf, mask: 0x8fde_8ffc }, // n92
    Spec1Row { mult: 0x8000_189f, mask: 0x8fee_8fe0 }, // n94
    Spec1Row { mult: 0xc000_1b27, mask: 0x8ff8_8ff4 }, // n96
    Spec1Row { mult: 0xd000_1a91, mask: 0x8ffe_8ff0 }, // n98
    Spec1Row { mult: 0xb000_1bef, mask: 0x8ffe_8fe4 }, // n100
    Spec1Row { mult: 0xd000_1871, mask: 0x8fdc_8ff8 }, // n102
    Spec1Row { mult: 0xd000_1871, mask: 0x8ffe_8ff8 }, // n104
    Spec1Row { mult: 0xd000_1871, mask: 0x8ffc_8fff }, // n106
    Spec1Row { mult: 0xd000_1871, mask: 0x8ffc_8fff }, // n108
    Spec1Row { mult: 0xb000_18ef, mask: 0x8ff4_8ffc }, // n110
    Spec1Row { mult: 0x3000_1867, mask: 0x8ffe_8ffe }, // n112
    Spec1Row { mult: 0xb000_18ef, mask: 0x8ffa_8ff8 }, // n114
    Spec1Row { mult: 0xb000_18ef, mask: 0x8ffe_8ff8 }, // n116
    Spec1Row { mult: 0xb000_18ef, mask: 0x8ffe_8ff9 }, // n118
    Spec1Row { mult: 0xb000_18ef, mask: 0x8ffc_8ff8 }, // n120
    Spec1Row { mult: 0xb000_18ef, mask: 0x8ffe_8ff8 }, // n122
    Spec1Row { mult: 0x4000_1809, mask: 0x8ffe_8ffc }, // n124
    Spec1Row { mult: 0xb000_18bf, mask: 0x8ffe_8ffc }, // n126
    Spec1Row { mult: 0x8000_1871, mask: 0x8ffc_8ffa }, // n128
];

pub(super) const PAIR1_W16_V1_ROWS: [Pair1Row; 21] = [
    Pair1Row { mult: 0x58f4_1bf3, rot: 3, mask0: 0x8ed7_8c13, mask1: 0x8eee_8c03 },  // n24
    Pair1Row { mult: 0x58f4_1bf3, rot: 3, mask0: 0x8ed7_8c13, mask1: 0x8eee_8c03 },  // n26
    Pair1Row { mult: 0x7aa2_be15, rot: 3, mask0: 0x8ed7_8c13, mask1: 0x8ece_8c03 },  // n28
    Pair1Row { mult: 0x7b22_9e11, rot: 3, mask0: 0x8ed7_8c13, mask1: 0x8ece_8c03 },  // n30
    Pair1Row { mult: 0x3b22_be15, rot: 3, mask0: 0x8ed7_8c13, mask1: 0x8ece_8c03 },  // n32
    Pair1Row { mult: 0x46c6_3e17, rot: 19, mask0: 0x8f9a_8e6e, mask1: 0x8e25_8ffe }, // n34
    Pair1Row { mult: 0x46c6_3e17, rot: 19, mask0: 0x8f9a_8e6e, mask1: 0x8e25_8ffe }, // n36
    Pair1Row { mult: 0x46c6_3e17, rot: 19, mask0: 0x8e6e_8f9a, mask1: 0x8e25_8ffe }, // n38
    Pair1Row { mult: 0x46c6_3e17, rot: 19, mask0: 0x8f9a_8e6e, mask1: 0x8e25_8ffe }, // n40
    Pair1Row { mult: 0xf75d_60ff, rot: 19, mask0: 0x8e6e_8f9a, mask1: 0x8e25_8ffe }, // n42
    Pair1Row { mult: 0xf75d_60ff, rot: 19, mask0: 0x8e6e_8f9a, mask1: 0x8e25_8ffe }, // n44
    Pair1Row { mult: 0xf75d_60ff, rot: 19, mask0: 0x8e6e_8f9a, mask1: 0x8e25_8ffe }, // n46
    Pair1Row { mult: 0xf75d_60ff, rot: 19, mask0: 0x8e6e_8f9a, mask1: 0x8e25_8ffe }, // n48
    Pair1Row { mult: 0xf75d_60ff, rot: 19, mask0: 0x8e6e_8f9a, mask1: 0x8e25_8ffe }, // n50
    Pair1Row { mult: 0xf75d_60ff, rot: 19, mask0: 0x8e6e_8f9a, mask1: 0x8e25_8ffe }, // n52
    Pair1Row { mult: 0xf75d_60ff, rot: 19, mask0: 0x8e6e_8f9a, mask1: 0x8e25_8ffe }, // n54
    Pair1Row { mult: 0x8243_9f67, rot: 19, mask0: 0x8e6e_8f9a, mask1: 0x8e25_8fae }, // n56
    Pair1Row { mult: 0xe2c7_fc0d, rot: 19, mask0: 0x8f40_8fb0, mask1: 0x8f91_8f89 }, // n58
    Pair1Row { mult: 0xe2c7_fc0d, rot: 19, mask0: 0x8f40_8fa0, mask1: 0x8f11_8fc9 }, // n60
    Pair1Row { mult: 0xe2c7_fc0d, rot: 19, mask0: 0x8f40_8fa0, mask1: 0x8f11_8fc9 }, // n62
    Pair1Row { mult: 0xe2c7_fc0d, rot: 19, mask0: 0x8f40_8fa0, mask1: 0x8f11_8fc9 }, // n64
];

pub(super) const PAIR1_W18_V3_ROWS: [Pair1Row; 25] = [
    Pair1Row { mult: 0x46e6_161f, rot: 19, mask0: 0x8f9a_8e6e, mask1: 0x8e25_8ffe }, // n32
    Pair1Row { mult: 0x46e6_161f, rot: 19, mask0: 0x8f9a_8e6e, mask1: 0x8e25_8ffe }, // n34
    Pair1Row { mult: 0x8820_4307, rot: 19, mask0: 0x8fb5_8e56, mask1: 0x8e0a_8ffe }, // n36
    Pair1Row { mult: 0x8820_4307, rot: 19, mask0: 0x8fb4_8e56, mask1: 0x8e0b_8ffe }, // n38
    Pair1Row { mult: 0x8a79_4117, rot: 19, mask0: 0x8fb4_8e4e, mask1: 0x8e1b_8ffe }, // n40
    Pair1Row { mult: 0xca21_4107, rot: 19, mask0: 0x8f90_8ec6, mask1: 0x8e22_8ffe }, // n42
    Pair1Row { mult: 0xca21_4107, rot: 19, mask0: 0x8f92_8e8e, mask1: 0x8e2d_8ffe }, // n44
    Pair1Row { mult: 0xca21_4107, rot: 19, mask0: 0x8f92_8e8e, mask1: 0x8e2d_8ffe }, // n46
    Pair1Row { mult: 0xca21_4107, rot: 19, mask0: 0x8fd4_8eca, mask1: 0x8e6f_8ffa }, // n48
    Pair1Row { mult: 0xa28a_40f1, rot: 19, mask0: 0x8f40_8fa0, mask1: 0x8f11_8fc9 }, // n50
    Pair1Row { mult: 0xa28a_40f1, rot: 19, mask0: 0x8f40_8fa0, mask1: 0x8f11_8fc9 }, // n52
    Pair1Row { mult: 0xa28a_40f1, rot: 19, mask0: 0x8f40_8fa0, mask1: 0x8f11_8fc9 }, // n54
    Pair1Row { mult: 0xe6ce_3f17, rot: 19, mask0: 0x8f6e_8f58, mask1: 0x8eaf_8fbc }, // n56
    Pair1Row { mult: 0x8663_95e5, rot: 19, mask0: 0x8f53_8fa0, mask1: 0x8f06_8fc9 }, // n58
    Pair1Row { mult: 0xea45_7c6d, rot: 19, mask0: 0x8f40_8fa0, mask1: 0x8f11_8fc9 }, // n60
    Pair1Row { mult: 0x9bde_15b9, rot: 19, mask0: 0x8f40_8fa8, mask1: 0x8f11_8fc1 }, // n62
    Pair1Row { mult: 0x9bde_15b9, rot: 19, mask0: 0x8f40_8fa8, mask1: 0x8f11_8fc1 }, // n64
    Pair1Row { mult: 0x9bde_15b9, rot: 19, mask0: 0x8f50_8faa, mask1: 0x8f01_8fc3 }, // n66
    Pair1Row { mult: 0x9bde_15b9, rot: 19, mask0: 0x8f40_8fa8, mask1: 0x8f11_8fc1 }, // n68
    Pair1Row { mult: 0xe4c7_ce0d, rot: 19, mask0: 0x8f40_8fb2, mask1: 0x8f91_8f89 }, // n70
    Pair1Row { mult: 0xe4c7_ce0d, rot: 19, mask0: 0x8f40_8fb2, mask1: 0x8f91_8f89 }, // n72
    Pair1Row { mult: 0xe4c7_ce0d, rot: 19, mask0: 0x8f40_8fb2, mask1: 0x8f91_8f89 }, // n74
    Pair1Row { mult: 0xe4c7_ce0d, rot: 19, mask0: 0x8f40_8fb2, mask1: 0x8f91_8f89 }, // n76
    Pair1Row { mult: 0xe4c7_ce0d, rot: 19, mask0: 0x8f40_8fb2, mask1: 0x8f91_8f89 }, // n78
    Pair1Row { mult: 0xe2c7_ce0d, rot: 19, mask0: 0x8f42_8fb0, mask1: 0x8f11_8fe1 }, // n80
];

pub(super) const PAIR1_V2_ROWS: [Pair1Row; 33] = [
    Pair1Row { mult: 0x58f6_1a13, rot: 3, mask0: 0x8e35_8b23, mask1: 0x8efa_8913 },  // n16
    Pair1Row { mult: 0x58f6_1bf3, rot: 3, mask0: 0x8e31_8a23, mask1: 0x8efe_8803 },  // n18
    Pair1Row { mult: 0x58f6_1bf3, rot: 3, mask0: 0x8e31_8a23, mask1: 0x8efe_8803 },  // n20
    Pair1Row { mult: 0x58f4_1c0b, rot: 3, mask0: 0x8e6d_8aa8, mask1: 0x8efa_8917 },  // n22
    Pair1Row { mult: 0xd914_1c2b, rot: 3, mask0: 0x8e1e_8c11, mask1: 0x8f50_8999 },  // n24
    Pair1Row { mult: 0x58f4_1bf3, rot: 3, mask0: 0x8ed7_8c13, mask1: 0x8eee_8c03 },  // n26
    Pair1Row { mult: 0x7aa2_be15, rot: 3, mask0: 0x8ed7_8c13, mask1: 0x8ece_8c03 },  // n28
    Pair1Row { mult: 0x7b22_9e11, rot: 3, mask0: 0x8ed7_8c13, mask1: 0x8ece_8c03 },  // n30
    Pair1Row { mult: 0x3b22_be15, rot: 3, mask0: 0x8ed7_8c13, mask1: 0x8ece_8c03 },  // n32
    Pair1Row { mult: 0x46c6_3e17, rot: 19, mask0: 0x8f9a_8e6e, mask1: 0x8e25_8ffe }, // n34
    Pair1Row { mult: 0x46c6_3e17, rot: 19, mask0: 0x8f9a_8e6e, mask1: 0x8e25_8ffe }, // n36
    Pair1Row { mult: 0x46c6_3e17, rot: 19, mask0: 0x8e6e_8f9a, mask1: 0x8e25_8ffe }, // n38
    Pair1Row { mult: 0x46c6_3e17, rot: 19, mask0: 0x8f9a_8e6e, mask1: 0x8e25_8ffe }, // n40
    Pair1Row { mult: 0xf75d_60ff, rot: 19, mask0: 0x8e6e_8f9a, mask1: 0x8e25_8ffe }, // n42
    Pair1Row { mult: 0xf75d_60ff, rot: 19, mask0: 0x8e6e_8f9a, mask1: 0x8e25_8ffe }, // n44
    Pair1Row { mult: 0xf75d_60ff, rot: 19, mask0: 0x8e6e_8f9a, mask1: 0x8e25_8ffe }, // n46
    Pair1Row { mult: 0xca21_4107, rot: 19, mask0: 0x8f90_8ece, mask1: 0x8e2f_8ffe }, // n48
    Pair1Row { mult: 0xa28a_40f1, rot: 19, mask0: 0x8f40_8fa0, mask1: 0x8f11_8fc9 }, // n50
    Pair1Row { mult: 0xa28a_40f1, rot: 19, mask0: 0x8f40_8fa0, mask1: 0x8f11_8fc9 }, // n52
    Pair1Row { mult: 0xa28a_40f1, rot: 19, mask0: 0x8f40_8fa0, mask1: 0x8f11_8fc9 }, // n54
    Pair1Row { mult: 0xe6ce_3f17, rot: 19, mask0: 0x8f6e_8f58, mask1: 0x8eaf_8fbc }, // n56
    Pair1Row { mult: 0x8663_95e5, rot: 19, mask0: 0x8f53_8fa0, mask1: 0x8f06_8fc9 }, // n58
    Pair1Row { mult: 0xea45_7c6d, rot: 19, mask0: 0x8f40_8fa0, mask1: 0x8f11_8fc9 }, // n60
    Pair1Row { mult: 0x9bde_15b9, rot: 19, mask0: 0x8f40_8fa8, mask1: 0x8f11_8fc1 }, // n62
    Pair1Row { mult: 0x9bde_15b9, rot: 19, mask0: 0x8f40_8fa8, mask1: 0x8f11_8fc1 }, // n64
    Pair1Row { mult: 0x9bde_15b9, rot: 19, mask0: 0x8f50_8faa, mask1: 0x8f01_8fc3 }, // n66
    Pair1Row { mult: 0x9bde_15b9, rot: 19, mask0: 0x8f40_8fa8, mask1: 0x8f11_8fc1 }, // n68
    Pair1Row { mult: 0xe4c7_ce0d, rot: 19, mask0: 0x8f40_8fb2, mask1: 0x8f91_8f89 }, // n70
    Pair1Row { mult: 0xe4c7_ce0d, rot: 19, mask0: 0x8f40_8fb2, mask1: 0x8f91_8f89 }, // n72
    Pair1Row { mult: 0xe4c7_ce0d, rot: 19, mask0: 0x8f40_8fb2, mask1: 0x8f91_8f89 }, // n74
    Pair1Row { mult: 0xe4c7_ce0d, rot: 19, mask0: 0x8f40_8fb2, mask1: 0x8f91_8f89 }, // n76
    Pair1Row { mult: 0xe4c7_ce0d, rot: 19, mask0: 0x8f40_8fb2, mask1: 0x8f91_8f89 }, // n78
    Pair1Row { mult: 0xe2c7_ce0d, rot: 19, mask0: 0x8f42_8fb0, mask1: 0x8f11_8fe1 }, // n80
];
