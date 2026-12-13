# Evaluation of ens_v1 on the test split

30,864 labelled regions from 1,929 pages of 297 held-out records (1,448 regions unlabelable: {'non_standard_layout': 1064, 'image_failed:NO_LAYOUT': 384}). Median true error 0.048 mV; 23.3% above 0.1 mV. Intervals: 90 % record-level bootstrap. Generated 2026-12-12T15:02:43Z at commit 0576ca35a3a9.

## Success criteria (section 1)

- **1_guarantee_holds**: met. test FAR 0.0820 (90 % CI 0.0772-0.0871) at tau 0.1 mV, alpha 0.1
- **2_beats_both_baselines**: met. yield 0.8345 vs baseline1 0.6956, baseline2 0.0000
- **3_run_end_to_end_from_bundle**: met. data/runtime_demo/out (v1-cuda, uncalibrated): 14/14 inputs packaged {'processed': 12, 'rejected': 2}, all package files present; data/runtime_demo/out_mps (v1-mps, calibrated): 14/14 inputs packaged {'processed': 12, 'rejected': 2}, all package files present. Checked on the machine that built the bundle, not a fresh one.
- **4_regenerated_by_one_command**: checked outside the evaluator. compare digest.txt of a clean rerun (scripts/evaluate_all.sh)

## Guarantee and yield at every operating point

| Scorer | Units | τ | α | u ≤ | Calib yield | Test yield | Test FAR | FAR lo | FAR hi | FAR ≤ α |
|---|---|---|---|---|---|---|---|---|---|---|
| ens_v1_m0 | regions | 0.030 | 0.050 | -3.250 | 0.276 | 0.297 | 0.041 | 0.037 | 0.045 | yes |
| ens_v1_m0 | strict | 0.030 | 0.050 | — | 0.000 | 0.000 | 0.000 | — | — | yes |
| ens_v1_m0 | regions | 0.030 | 0.100 | -3.203 | 0.301 | 0.321 | 0.070 | 0.065 | 0.075 | yes |
| ens_v1_m0 | strict | 0.030 | 0.100 | -3.297 | 0.266 | 0.273 | 0.021 | 0.018 | 0.024 | yes |
| ens_v1_m0 | regions | 0.030 | 0.200 | -3.078 | 0.362 | 0.386 | 0.190 | 0.182 | 0.199 | yes |
| ens_v1_m0 | strict | 0.030 | 0.200 | -3.172 | 0.350 | 0.337 | 0.097 | 0.091 | 0.103 | yes |
| ens_v1_m0 | regions | 0.050 | 0.050 | -2.812 | 0.496 | 0.520 | 0.043 | 0.039 | 0.046 | yes |
| ens_v1_m0 | strict | 0.050 | 0.050 | -2.859 | 0.512 | 0.497 | 0.025 | 0.023 | 0.028 | yes |
| ens_v1_m0 | regions | 0.050 | 0.100 | -2.734 | 0.532 | 0.558 | 0.084 | 0.079 | 0.089 | yes |
| ens_v1_m0 | strict | 0.050 | 0.100 | -2.703 | 0.572 | 0.572 | 0.103 | 0.098 | 0.109 | **no** |
| ens_v1_m0 | regions | 0.050 | 0.200 | -2.562 | 0.611 | 0.632 | 0.182 | 0.174 | 0.189 | yes |
| ens_v1_m0 | strict | 0.050 | 0.200 | -2.578 | 0.636 | 0.626 | 0.174 | 0.166 | 0.181 | yes |
| ens_v1_m0 | regions | 0.070 | 0.050 | -2.484 | 0.644 | 0.664 | 0.044 | 0.041 | 0.048 | yes |
| ens_v1_m0 | strict | 0.070 | 0.050 | -2.547 | 0.653 | 0.638 | 0.023 | 0.021 | 0.026 | yes |
| ens_v1_m0 | regions | 0.070 | 0.100 | -2.391 | 0.683 | 0.703 | 0.085 | 0.081 | 0.090 | yes |
| ens_v1_m0 | strict | 0.070 | 0.100 | -2.422 | 0.690 | 0.689 | 0.070 | 0.066 | 0.075 | yes |
| ens_v1_m0 | regions | 0.070 | 0.200 | -2.141 | 0.773 | 0.789 | 0.181 | 0.174 | 0.189 | yes |
| ens_v1_m0 | strict | 0.070 | 0.200 | -2.109 | 0.785 | 0.799 | 0.191 | 0.183 | 0.199 | yes |
| ens_v1_m0 | regions | 0.100 | 0.050 | -2.141 | 0.773 | 0.789 | 0.035 | 0.032 | 0.038 | yes |
| ens_v1_m0 | strict | 0.100 | 0.050 | -2.203 | 0.761 | 0.769 | 0.019 | 0.017 | 0.021 | yes |
| ens_v1_m0 | regions | 0.100 | 0.100 | -1.984 | 0.821 | 0.835 | 0.083 | 0.078 | 0.088 | yes |
| ens_v1_m0 | strict | 0.100 | 0.100 | -2.031 | 0.801 | 0.823 | 0.070 | 0.066 | 0.075 | yes |
| ens_v1_m0 | regions | 0.100 | 0.200 | -1.508 | 0.931 | 0.940 | 0.184 | 0.173 | 0.194 | yes |
| ens_v1_m0 | strict | 0.100 | 0.200 | -1.648 | 0.892 | 0.915 | 0.162 | 0.152 | 0.171 | yes |
| ens_v1_m0 | regions | 0.150 | 0.050 | -1.664 | 0.901 | 0.912 | 0.041 | 0.037 | 0.045 | yes |
| ens_v1_m0 | strict | 0.150 | 0.050 | -1.648 | 0.892 | 0.915 | 0.044 | 0.040 | 0.048 | yes |
| ens_v1_m0 | regions | 0.150 | 0.100 | -1.367 | 0.950 | 0.959 | 0.086 | 0.079 | 0.093 | yes |
| ens_v1_m0 | strict | 0.150 | 0.100 | -1.469 | 0.933 | 0.946 | 0.074 | 0.068 | 0.080 | yes |
| ens_v1_m0 | regions | 0.150 | 0.200 | 0.157 | 1.000 | 1.000 | 0.124 | 0.111 | 0.135 | yes |
| ens_v1_m0 | strict | 0.150 | 0.200 | -0.389 | 1.000 | 0.999 | 0.123 | 0.111 | 0.134 | yes |
| ens_v1_m0 | regions | 0.200 | 0.050 | -1.281 | 0.960 | 0.968 | 0.037 | 0.033 | 0.041 | yes |
| ens_v1_m0 | strict | 0.200 | 0.050 | -1.305 | 0.953 | 0.966 | 0.034 | 0.031 | 0.038 | yes |
| ens_v1_m0 | regions | 0.200 | 0.100 | 0.157 | 1.000 | 1.000 | 0.067 | 0.058 | 0.076 | yes |
| ens_v1_m0 | strict | 0.200 | 0.100 | -0.389 | 1.000 | 0.999 | 0.066 | 0.058 | 0.075 | yes |
| ens_v1_m0 | regions | 0.200 | 0.200 | 0.157 | 1.000 | 1.000 | 0.067 | 0.058 | 0.076 | yes |
| ens_v1_m0 | strict | 0.200 | 0.200 | -0.389 | 1.000 | 0.999 | 0.066 | 0.058 | 0.075 | yes |
| ens_v1_m0 | regions | 0.300 | 0.050 | 0.157 | 1.000 | 1.000 | 0.024 | 0.018 | 0.030 | yes |
| ens_v1_m0 | strict | 0.300 | 0.050 | -0.389 | 1.000 | 0.999 | 0.023 | 0.018 | 0.029 | yes |
| ens_v1_m0 | regions | 0.300 | 0.100 | 0.157 | 1.000 | 1.000 | 0.024 | 0.018 | 0.030 | yes |
| ens_v1_m0 | strict | 0.300 | 0.100 | -0.389 | 1.000 | 0.999 | 0.023 | 0.018 | 0.029 | yes |
| ens_v1_m0 | regions | 0.300 | 0.200 | 0.157 | 1.000 | 1.000 | 0.024 | 0.018 | 0.030 | yes |
| ens_v1_m0 | strict | 0.300 | 0.200 | -0.389 | 1.000 | 0.999 | 0.023 | 0.018 | 0.029 | yes |
| baseline1 | regions | 0.030 | 0.050 | -3.594 | 0.070 | 0.082 | 0.041 | 0.028 | 0.055 | yes |
| baseline1 | strict | 0.030 | 0.050 | — | 0.000 | 0.000 | 0.000 | — | — | yes |
| baseline1 | regions | 0.030 | 0.100 | -3.407 | 0.120 | 0.134 | 0.088 | 0.074 | 0.103 | yes |
| baseline1 | strict | 0.030 | 0.100 | — | 0.000 | 0.000 | 0.000 | — | — | yes |
| baseline1 | regions | 0.030 | 0.200 | -3.202 | 0.200 | 0.224 | 0.187 | 0.171 | 0.202 | yes |
| baseline1 | strict | 0.030 | 0.200 | -3.261 | 0.182 | 0.197 | 0.158 | 0.142 | 0.174 | yes |
| baseline1 | regions | 0.050 | 0.050 | -3.301 | 0.160 | 0.178 | 0.039 | 0.032 | 0.048 | yes |
| baseline1 | strict | 0.050 | 0.050 | — | 0.000 | 0.000 | 0.000 | — | — | yes |
| baseline1 | regions | 0.050 | 0.100 | -3.133 | 0.230 | 0.260 | 0.080 | 0.071 | 0.090 | yes |
| baseline1 | strict | 0.050 | 0.100 | — | 0.000 | 0.000 | 0.000 | — | — | yes |
| baseline1 | regions | 0.050 | 0.200 | -2.858 | 0.410 | 0.448 | 0.183 | 0.172 | 0.193 | yes |
| baseline1 | strict | 0.050 | 0.200 | -2.835 | 0.431 | 0.464 | 0.191 | 0.181 | 0.202 | yes |
| baseline1 | regions | 0.070 | 0.050 | -3.078 | 0.260 | 0.292 | 0.045 | 0.038 | 0.052 | yes |
| baseline1 | strict | 0.070 | 0.050 | — | 0.000 | 0.000 | 0.000 | — | — | yes |
| baseline1 | regions | 0.070 | 0.100 | -2.870 | 0.400 | 0.440 | 0.092 | 0.085 | 0.101 | yes |
| baseline1 | strict | 0.070 | 0.100 | -2.867 | 0.411 | 0.442 | 0.093 | 0.086 | 0.102 | yes |
| baseline1 | regions | 0.070 | 0.200 | -2.512 | 0.660 | 0.686 | 0.190 | 0.180 | 0.200 | yes |
| baseline1 | strict | 0.070 | 0.200 | -2.528 | 0.623 | 0.676 | 0.185 | 0.175 | 0.196 | yes |
| baseline1 | regions | 0.100 | 0.050 | -2.760 | 0.480 | 0.516 | 0.047 | 0.041 | 0.053 | yes |
| baseline1 | strict | 0.100 | 0.050 | -2.851 | 0.421 | 0.453 | 0.035 | 0.030 | 0.041 | yes |
| baseline1 | regions | 0.100 | 0.100 | -2.497 | 0.670 | 0.696 | 0.095 | 0.087 | 0.103 | yes |
| baseline1 | strict | 0.100 | 0.100 | -2.545 | 0.613 | 0.665 | 0.086 | 0.078 | 0.094 | yes |
| baseline1 | regions | 0.100 | 0.200 | -1.942 | 0.910 | 0.922 | 0.183 | 0.172 | 0.193 | yes |
| baseline1 | strict | 0.100 | 0.200 | -2.267 | 0.822 | 0.815 | 0.135 | 0.126 | 0.144 | yes |
| baseline1 | regions | 0.150 | 0.050 | -2.299 | 0.780 | 0.801 | 0.043 | 0.039 | 0.048 | yes |
| baseline1 | strict | 0.150 | 0.050 | -2.453 | 0.690 | 0.722 | 0.029 | 0.025 | 0.033 | yes |
| baseline1 | regions | 0.150 | 0.100 | -1.904 | 0.920 | 0.931 | 0.083 | 0.076 | 0.090 | yes |
| baseline1 | strict | 0.150 | 0.100 | -1.942 | 0.923 | 0.922 | 0.079 | 0.073 | 0.086 | yes |
| baseline1 | regions | 0.150 | 0.200 | -0.290 | 1.000 | 1.000 | 0.124 | 0.111 | 0.135 | yes |
| baseline1 | strict | 0.150 | 0.200 | -1.047 | 1.000 | 0.996 | 0.120 | 0.109 | 0.131 | yes |
| baseline1 | regions | 0.200 | 0.050 | -1.857 | 0.930 | 0.940 | 0.036 | 0.032 | 0.041 | yes |
| baseline1 | strict | 0.200 | 0.050 | -1.942 | 0.923 | 0.922 | 0.032 | 0.028 | 0.035 | yes |
| baseline1 | regions | 0.200 | 0.100 | -0.290 | 1.000 | 1.000 | 0.067 | 0.058 | 0.076 | yes |
| baseline1 | strict | 0.200 | 0.100 | -1.047 | 1.000 | 0.996 | 0.063 | 0.056 | 0.072 | yes |
| baseline1 | regions | 0.200 | 0.200 | -0.290 | 1.000 | 1.000 | 0.067 | 0.058 | 0.076 | yes |
| baseline1 | strict | 0.200 | 0.200 | -1.047 | 1.000 | 0.996 | 0.063 | 0.056 | 0.072 | yes |
| baseline1 | regions | 0.300 | 0.050 | -0.290 | 1.000 | 1.000 | 0.024 | 0.018 | 0.030 | yes |
| baseline1 | strict | 0.300 | 0.050 | -1.047 | 1.000 | 0.996 | 0.021 | 0.017 | 0.026 | yes |
| baseline1 | regions | 0.300 | 0.100 | -0.290 | 1.000 | 1.000 | 0.024 | 0.018 | 0.030 | yes |
| baseline1 | strict | 0.300 | 0.100 | -1.047 | 1.000 | 0.996 | 0.021 | 0.017 | 0.026 | yes |
| baseline1 | regions | 0.300 | 0.200 | -0.290 | 1.000 | 1.000 | 0.024 | 0.018 | 0.030 | yes |
| baseline1 | strict | 0.300 | 0.200 | -1.047 | 1.000 | 0.996 | 0.021 | 0.017 | 0.026 | yes |
| baseline2 | regions | 0.030 | 0.050 | — | 0.000 | 0.000 | 0.000 | — | — | yes |
| baseline2 | strict | 0.030 | 0.050 | — | 0.000 | 0.000 | 0.000 | — | — | yes |
| baseline2 | regions | 0.030 | 0.100 | — | 0.000 | 0.000 | 0.000 | — | — | yes |
| baseline2 | strict | 0.030 | 0.100 | — | 0.000 | 0.000 | 0.000 | — | — | yes |
| baseline2 | regions | 0.030 | 0.200 | — | 0.000 | 0.000 | 0.000 | — | — | yes |
| baseline2 | strict | 0.030 | 0.200 | — | 0.000 | 0.000 | 0.000 | — | — | yes |
| baseline2 | regions | 0.050 | 0.050 | — | 0.000 | 0.000 | 0.000 | — | — | yes |
| baseline2 | strict | 0.050 | 0.050 | — | 0.000 | 0.000 | 0.000 | — | — | yes |
| baseline2 | regions | 0.050 | 0.100 | — | 0.000 | 0.000 | 0.000 | — | — | yes |
| baseline2 | strict | 0.050 | 0.100 | — | 0.000 | 0.000 | 0.000 | — | — | yes |
| baseline2 | regions | 0.050 | 0.200 | — | 0.000 | 0.000 | 0.000 | — | — | yes |
| baseline2 | strict | 0.050 | 0.200 | — | 0.000 | 0.000 | 0.000 | — | — | yes |
| baseline2 | regions | 0.070 | 0.050 | — | 0.000 | 0.000 | 0.000 | — | — | yes |
| baseline2 | strict | 0.070 | 0.050 | — | 0.000 | 0.000 | 0.000 | — | — | yes |
| baseline2 | regions | 0.070 | 0.100 | — | 0.000 | 0.000 | 0.000 | — | — | yes |
| baseline2 | strict | 0.070 | 0.100 | — | 0.000 | 0.000 | 0.000 | — | — | yes |
| baseline2 | regions | 0.070 | 0.200 | — | 0.000 | 0.000 | 0.000 | — | — | yes |
| baseline2 | strict | 0.070 | 0.200 | — | 0.000 | 0.000 | 0.000 | — | — | yes |
| baseline2 | regions | 0.100 | 0.050 | — | 0.000 | 0.000 | 0.000 | — | — | yes |
| baseline2 | strict | 0.100 | 0.050 | — | 0.000 | 0.000 | 0.000 | — | — | yes |
| baseline2 | regions | 0.100 | 0.100 | — | 0.000 | 0.000 | 0.000 | — | — | yes |
| baseline2 | strict | 0.100 | 0.100 | — | 0.000 | 0.000 | 0.000 | — | — | yes |
| baseline2 | regions | 0.100 | 0.200 | — | 0.000 | 0.000 | 0.000 | — | — | yes |
| baseline2 | strict | 0.100 | 0.200 | — | 0.000 | 0.000 | 0.000 | — | — | yes |
| baseline2 | regions | 0.150 | 0.050 | — | 0.000 | 0.000 | 0.000 | — | — | yes |
| baseline2 | strict | 0.150 | 0.050 | — | 0.000 | 0.000 | 0.000 | — | — | yes |
| baseline2 | regions | 0.150 | 0.100 | — | 0.000 | 0.000 | 0.000 | — | — | yes |
| baseline2 | strict | 0.150 | 0.100 | — | 0.000 | 0.000 | 0.000 | — | — | yes |
| baseline2 | regions | 0.150 | 0.200 | -0.160 | 0.990 | 0.991 | 0.122 | 0.110 | 0.134 | yes |
| baseline2 | strict | 0.150 | 0.200 | — | 0.000 | 0.000 | 0.000 | — | — | yes |
| baseline2 | regions | 0.200 | 0.050 | — | 0.000 | 0.000 | 0.000 | — | — | yes |
| baseline2 | strict | 0.200 | 0.050 | — | 0.000 | 0.000 | 0.000 | — | — | yes |
| baseline2 | regions | 0.200 | 0.100 | -0.160 | 0.990 | 0.991 | 0.066 | 0.057 | 0.075 | yes |
| baseline2 | strict | 0.200 | 0.100 | — | 0.000 | 0.000 | 0.000 | — | — | yes |
| baseline2 | regions | 0.200 | 0.200 | -0.160 | 0.990 | 0.991 | 0.066 | 0.057 | 0.075 | yes |
| baseline2 | strict | 0.200 | 0.200 | -0.129 | 0.993 | 0.992 | 0.066 | 0.057 | 0.075 | yes |
| baseline2 | regions | 0.300 | 0.050 | -0.160 | 0.990 | 0.991 | 0.024 | 0.018 | 0.030 | yes |
| baseline2 | strict | 0.300 | 0.050 | -2.595 | 0.182 | 0.129 | 0.011 | 0.006 | 0.017 | yes |
| baseline2 | regions | 0.300 | 0.100 | -0.160 | 0.990 | 0.991 | 0.024 | 0.018 | 0.030 | yes |
| baseline2 | strict | 0.300 | 0.100 | -0.129 | 0.993 | 0.992 | 0.024 | 0.018 | 0.030 | yes |
| baseline2 | regions | 0.300 | 0.200 | -0.160 | 0.990 | 0.991 | 0.024 | 0.018 | 0.030 | yes |
| baseline2 | strict | 0.300 | 0.200 | -0.129 | 0.993 | 0.992 | 0.024 | 0.018 | 0.030 | yes |
| abl_image_only | regions | 0.030 | 0.050 | -3.312 | 0.247 | 0.266 | 0.033 | 0.029 | 0.038 | yes |
| abl_image_only | strict | 0.030 | 0.050 | — | 0.000 | 0.000 | 0.000 | — | — | yes |
| abl_image_only | regions | 0.030 | 0.100 | -3.219 | 0.297 | 0.315 | 0.081 | 0.076 | 0.088 | yes |
| abl_image_only | strict | 0.030 | 0.100 | — | 0.000 | 0.000 | 0.000 | — | — | yes |
| abl_image_only | regions | 0.030 | 0.200 | -3.109 | 0.351 | 0.371 | 0.172 | 0.164 | 0.181 | yes |
| abl_image_only | strict | 0.030 | 0.200 | -3.172 | 0.330 | 0.339 | 0.119 | 0.113 | 0.127 | yes |
| abl_image_only | regions | 0.050 | 0.050 | -2.875 | 0.471 | 0.493 | 0.037 | 0.034 | 0.041 | yes |
| abl_image_only | strict | 0.050 | 0.050 | -2.891 | 0.498 | 0.485 | 0.033 | 0.030 | 0.037 | yes |
| abl_image_only | regions | 0.050 | 0.100 | -2.750 | 0.531 | 0.554 | 0.089 | 0.084 | 0.095 | yes |
| abl_image_only | strict | 0.050 | 0.100 | -2.781 | 0.556 | 0.539 | 0.073 | 0.068 | 0.078 | yes |
| abl_image_only | regions | 0.050 | 0.200 | -2.594 | 0.604 | 0.623 | 0.175 | 0.167 | 0.182 | yes |
| abl_image_only | strict | 0.050 | 0.200 | -2.578 | 0.633 | 0.630 | 0.183 | 0.175 | 0.191 | yes |
| abl_image_only | regions | 0.070 | 0.050 | -2.531 | 0.632 | 0.650 | 0.041 | 0.038 | 0.045 | yes |
| abl_image_only | strict | 0.070 | 0.050 | -2.578 | 0.633 | 0.630 | 0.030 | 0.026 | 0.033 | yes |
| abl_image_only | regions | 0.070 | 0.100 | -2.406 | 0.682 | 0.702 | 0.090 | 0.085 | 0.096 | yes |
| abl_image_only | strict | 0.070 | 0.100 | -2.453 | 0.680 | 0.684 | 0.071 | 0.067 | 0.076 | yes |
| abl_image_only | regions | 0.070 | 0.200 | -2.156 | 0.773 | 0.788 | 0.182 | 0.174 | 0.190 | yes |
| abl_image_only | strict | 0.070 | 0.200 | -2.156 | 0.778 | 0.788 | 0.182 | 0.174 | 0.190 | yes |
| abl_image_only | regions | 0.100 | 0.050 | -2.156 | 0.773 | 0.788 | 0.038 | 0.035 | 0.042 | yes |
| abl_image_only | strict | 0.100 | 0.050 | -2.234 | 0.751 | 0.763 | 0.021 | 0.019 | 0.023 | yes |
| abl_image_only | regions | 0.100 | 0.100 | -2.000 | 0.821 | 0.834 | 0.083 | 0.078 | 0.088 | yes |
| abl_image_only | strict | 0.100 | 0.100 | -2.125 | 0.795 | 0.798 | 0.047 | 0.044 | 0.051 | yes |
| abl_image_only | regions | 0.100 | 0.200 | -1.531 | 0.931 | 0.941 | 0.185 | 0.174 | 0.195 | yes |
| abl_image_only | strict | 0.100 | 0.200 | -1.711 | 0.892 | 0.908 | 0.156 | 0.147 | 0.165 | yes |
| abl_image_only | regions | 0.150 | 0.050 | -1.727 | 0.891 | 0.905 | 0.035 | 0.032 | 0.039 | yes |
| abl_image_only | strict | 0.150 | 0.050 | -1.711 | 0.892 | 0.908 | 0.039 | 0.035 | 0.042 | yes |
| abl_image_only | regions | 0.150 | 0.100 | -1.398 | 0.950 | 0.958 | 0.086 | 0.079 | 0.093 | yes |
| abl_image_only | strict | 0.150 | 0.100 | -1.492 | 0.936 | 0.947 | 0.075 | 0.069 | 0.081 | yes |
| abl_image_only | regions | 0.150 | 0.200 | 0.076 | 1.000 | 1.000 | 0.124 | 0.111 | 0.135 | yes |
| abl_image_only | strict | 0.150 | 0.200 | -0.432 | 1.000 | 0.999 | 0.123 | 0.111 | 0.134 | yes |
| abl_image_only | regions | 0.200 | 0.050 | -1.312 | 0.961 | 0.968 | 0.036 | 0.032 | 0.041 | yes |
| abl_image_only | strict | 0.200 | 0.050 | -1.281 | 0.953 | 0.971 | 0.040 | 0.035 | 0.044 | yes |
| abl_image_only | regions | 0.200 | 0.100 | 0.076 | 1.000 | 1.000 | 0.067 | 0.058 | 0.076 | yes |
| abl_image_only | strict | 0.200 | 0.100 | -0.432 | 1.000 | 0.999 | 0.066 | 0.058 | 0.075 | yes |
| abl_image_only | regions | 0.200 | 0.200 | 0.076 | 1.000 | 1.000 | 0.067 | 0.058 | 0.076 | yes |
| abl_image_only | strict | 0.200 | 0.200 | -0.432 | 1.000 | 0.999 | 0.066 | 0.058 | 0.075 | yes |
| abl_image_only | regions | 0.300 | 0.050 | 0.076 | 1.000 | 1.000 | 0.024 | 0.018 | 0.030 | yes |
| abl_image_only | strict | 0.300 | 0.050 | -0.432 | 1.000 | 0.999 | 0.023 | 0.018 | 0.029 | yes |
| abl_image_only | regions | 0.300 | 0.100 | 0.076 | 1.000 | 1.000 | 0.024 | 0.018 | 0.030 | yes |
| abl_image_only | strict | 0.300 | 0.100 | -0.432 | 1.000 | 0.999 | 0.023 | 0.018 | 0.029 | yes |
| abl_image_only | regions | 0.300 | 0.200 | 0.076 | 1.000 | 1.000 | 0.024 | 0.018 | 0.030 | yes |
| abl_image_only | strict | 0.300 | 0.200 | -0.432 | 1.000 | 0.999 | 0.023 | 0.018 | 0.029 | yes |
| abl_no_grid | regions | 0.030 | 0.050 | -3.266 | 0.272 | 0.293 | 0.041 | 0.037 | 0.045 | yes |
| abl_no_grid | strict | 0.030 | 0.050 | — | 0.000 | 0.000 | 0.000 | — | — | yes |
| abl_no_grid | regions | 0.030 | 0.100 | -3.203 | 0.304 | 0.324 | 0.081 | 0.075 | 0.087 | yes |
| abl_no_grid | strict | 0.030 | 0.100 | -3.266 | 0.283 | 0.293 | 0.041 | 0.037 | 0.045 | yes |
| abl_no_grid | regions | 0.030 | 0.200 | -3.094 | 0.361 | 0.382 | 0.184 | 0.175 | 0.193 | yes |
| abl_no_grid | strict | 0.030 | 0.200 | -3.188 | 0.337 | 0.332 | 0.095 | 0.088 | 0.102 | yes |
| abl_no_grid | regions | 0.050 | 0.050 | -2.828 | 0.492 | 0.517 | 0.044 | 0.040 | 0.047 | yes |
| abl_no_grid | strict | 0.050 | 0.050 | -2.875 | 0.515 | 0.494 | 0.027 | 0.024 | 0.030 | yes |
| abl_no_grid | regions | 0.050 | 0.100 | -2.750 | 0.530 | 0.555 | 0.082 | 0.078 | 0.087 | yes |
| abl_no_grid | strict | 0.050 | 0.100 | -2.750 | 0.562 | 0.555 | 0.082 | 0.078 | 0.087 | yes |
| abl_no_grid | regions | 0.050 | 0.200 | -2.594 | 0.601 | 0.622 | 0.169 | 0.162 | 0.177 | yes |
| abl_no_grid | strict | 0.050 | 0.200 | -2.578 | 0.633 | 0.629 | 0.178 | 0.170 | 0.185 | yes |
| abl_no_grid | regions | 0.070 | 0.050 | -2.500 | 0.641 | 0.661 | 0.043 | 0.040 | 0.047 | yes |
| abl_no_grid | strict | 0.070 | 0.050 | -2.547 | 0.646 | 0.643 | 0.029 | 0.026 | 0.032 | yes |
| abl_no_grid | regions | 0.070 | 0.100 | -2.391 | 0.685 | 0.706 | 0.090 | 0.085 | 0.095 | yes |
| abl_no_grid | strict | 0.070 | 0.100 | -2.422 | 0.700 | 0.693 | 0.076 | 0.072 | 0.081 | yes |
| abl_no_grid | regions | 0.070 | 0.200 | -2.156 | 0.771 | 0.787 | 0.181 | 0.173 | 0.188 | yes |
| abl_no_grid | strict | 0.070 | 0.200 | -2.141 | 0.778 | 0.792 | 0.186 | 0.178 | 0.193 | yes |
| abl_no_grid | regions | 0.100 | 0.050 | -2.156 | 0.771 | 0.787 | 0.033 | 0.031 | 0.036 | yes |
| abl_no_grid | strict | 0.100 | 0.050 | -2.156 | 0.764 | 0.787 | 0.033 | 0.031 | 0.036 | yes |
| abl_no_grid | regions | 0.100 | 0.100 | -1.992 | 0.822 | 0.836 | 0.084 | 0.079 | 0.089 | yes |
| abl_no_grid | strict | 0.100 | 0.100 | -2.062 | 0.801 | 0.816 | 0.063 | 0.059 | 0.067 | yes |
| abl_no_grid | regions | 0.100 | 0.200 | -1.516 | 0.931 | 0.940 | 0.184 | 0.174 | 0.194 | yes |
| abl_no_grid | strict | 0.100 | 0.200 | -1.656 | 0.896 | 0.918 | 0.164 | 0.155 | 0.173 | yes |
| abl_no_grid | regions | 0.150 | 0.050 | -1.672 | 0.901 | 0.914 | 0.043 | 0.039 | 0.047 | yes |
| abl_no_grid | strict | 0.150 | 0.050 | -1.750 | 0.882 | 0.898 | 0.027 | 0.024 | 0.030 | yes |
| abl_no_grid | regions | 0.150 | 0.100 | -1.375 | 0.950 | 0.959 | 0.086 | 0.079 | 0.093 | yes |
| abl_no_grid | strict | 0.150 | 0.100 | -1.461 | 0.933 | 0.948 | 0.076 | 0.070 | 0.082 | yes |
| abl_no_grid | regions | 0.150 | 0.200 | 0.371 | 1.000 | 1.000 | 0.124 | 0.111 | 0.135 | yes |
| abl_no_grid | strict | 0.150 | 0.200 | -0.281 | 1.000 | 1.000 | 0.123 | 0.111 | 0.135 | yes |
| abl_no_grid | regions | 0.200 | 0.050 | -1.297 | 0.960 | 0.967 | 0.035 | 0.031 | 0.039 | yes |
| abl_no_grid | strict | 0.200 | 0.050 | -1.328 | 0.953 | 0.964 | 0.032 | 0.029 | 0.036 | yes |
| abl_no_grid | regions | 0.200 | 0.100 | 0.371 | 1.000 | 1.000 | 0.067 | 0.058 | 0.076 | yes |
| abl_no_grid | strict | 0.200 | 0.100 | -0.281 | 1.000 | 1.000 | 0.067 | 0.058 | 0.076 | yes |
| abl_no_grid | regions | 0.200 | 0.200 | 0.371 | 1.000 | 1.000 | 0.067 | 0.058 | 0.076 | yes |
| abl_no_grid | strict | 0.200 | 0.200 | -0.281 | 1.000 | 1.000 | 0.067 | 0.058 | 0.076 | yes |
| abl_no_grid | regions | 0.300 | 0.050 | 0.371 | 1.000 | 1.000 | 0.024 | 0.018 | 0.030 | yes |
| abl_no_grid | strict | 0.300 | 0.050 | -0.281 | 1.000 | 1.000 | 0.024 | 0.018 | 0.030 | yes |
| abl_no_grid | regions | 0.300 | 0.100 | 0.371 | 1.000 | 1.000 | 0.024 | 0.018 | 0.030 | yes |
| abl_no_grid | strict | 0.300 | 0.100 | -0.281 | 1.000 | 1.000 | 0.024 | 0.018 | 0.030 | yes |
| abl_no_grid | regions | 0.300 | 0.200 | 0.371 | 1.000 | 1.000 | 0.024 | 0.018 | 0.030 | yes |
| abl_no_grid | strict | 0.300 | 0.200 | -0.281 | 1.000 | 1.000 | 0.024 | 0.018 | 0.030 | yes |
| ens_v1 | regions | 0.030 | 0.050 | -3.241 | 0.281 | 0.301 | 0.038 | 0.035 | 0.042 | yes |
| ens_v1 | strict | 0.030 | 0.050 | — | 0.000 | 0.000 | 0.000 | — | — | yes |
| ens_v1 | regions | 0.030 | 0.100 | -3.181 | 0.311 | 0.332 | 0.083 | 0.078 | 0.089 | yes |
| ens_v1 | strict | 0.030 | 0.100 | -3.272 | 0.273 | 0.284 | 0.025 | 0.022 | 0.028 | yes |
| ens_v1 | regions | 0.030 | 0.200 | -3.084 | 0.360 | 0.383 | 0.182 | 0.172 | 0.191 | yes |
| ens_v1 | strict | 0.030 | 0.200 | -3.181 | 0.354 | 0.332 | 0.083 | 0.078 | 0.089 | yes |
| ens_v1 | regions | 0.050 | 0.050 | -2.803 | 0.501 | 0.525 | 0.045 | 0.041 | 0.048 | yes |
| ens_v1 | strict | 0.050 | 0.050 | -2.850 | 0.515 | 0.502 | 0.026 | 0.023 | 0.029 | yes |
| ens_v1 | regions | 0.050 | 0.100 | -2.741 | 0.531 | 0.556 | 0.079 | 0.075 | 0.084 | yes |
| ens_v1 | strict | 0.050 | 0.100 | -2.722 | 0.566 | 0.564 | 0.091 | 0.086 | 0.096 | yes |
| ens_v1 | regions | 0.050 | 0.200 | -2.566 | 0.611 | 0.632 | 0.181 | 0.173 | 0.189 | yes |
| ens_v1 | strict | 0.050 | 0.200 | -2.566 | 0.643 | 0.632 | 0.181 | 0.173 | 0.189 | yes |
| ens_v1 | regions | 0.070 | 0.050 | -2.497 | 0.641 | 0.660 | 0.038 | 0.035 | 0.041 | yes |
| ens_v1 | strict | 0.070 | 0.050 | -2.559 | 0.653 | 0.634 | 0.019 | 0.017 | 0.022 | yes |
| ens_v1 | regions | 0.070 | 0.100 | -2.394 | 0.681 | 0.702 | 0.084 | 0.079 | 0.089 | yes |
| ens_v1 | strict | 0.070 | 0.100 | -2.416 | 0.690 | 0.692 | 0.073 | 0.069 | 0.078 | yes |
| ens_v1 | regions | 0.070 | 0.200 | -2.153 | 0.770 | 0.787 | 0.179 | 0.171 | 0.187 | yes |
| ens_v1 | strict | 0.070 | 0.200 | -2.116 | 0.781 | 0.798 | 0.190 | 0.182 | 0.198 | yes |
| ens_v1 | regions | 0.100 | 0.050 | -2.122 | 0.780 | 0.796 | 0.040 | 0.037 | 0.043 | yes |
| ens_v1 | strict | 0.100 | 0.050 | -2.206 | 0.761 | 0.769 | 0.017 | 0.015 | 0.019 | yes |
| ens_v1 | regions | 0.100 | 0.100 | -1.991 | 0.820 | 0.834 | 0.082 | 0.077 | 0.087 | yes |
| ens_v1 | strict | 0.100 | 0.100 | -2.044 | 0.801 | 0.820 | 0.066 | 0.062 | 0.070 | yes |
| ens_v1 | regions | 0.100 | 0.200 | -1.514 | 0.930 | 0.940 | 0.184 | 0.174 | 0.194 | yes |
| ens_v1 | strict | 0.100 | 0.200 | -1.648 | 0.892 | 0.917 | 0.163 | 0.154 | 0.172 | yes |
| ens_v1 | regions | 0.150 | 0.050 | -1.670 | 0.900 | 0.913 | 0.041 | 0.038 | 0.045 | yes |
| ens_v1 | strict | 0.150 | 0.050 | -1.648 | 0.892 | 0.917 | 0.046 | 0.042 | 0.049 | yes |
| ens_v1 | regions | 0.150 | 0.100 | -1.369 | 0.950 | 0.959 | 0.087 | 0.080 | 0.094 | yes |
| ens_v1 | strict | 0.150 | 0.100 | -1.455 | 0.933 | 0.948 | 0.076 | 0.070 | 0.082 | yes |
| ens_v1 | regions | 0.150 | 0.200 | 0.180 | 1.000 | 1.000 | 0.124 | 0.111 | 0.135 | yes |
| ens_v1 | strict | 0.150 | 0.200 | -0.370 | 1.000 | 1.000 | 0.123 | 0.111 | 0.135 | yes |
| ens_v1 | regions | 0.200 | 0.050 | -1.288 | 0.960 | 0.968 | 0.036 | 0.032 | 0.040 | yes |
| ens_v1 | strict | 0.200 | 0.050 | -1.309 | 0.953 | 0.966 | 0.034 | 0.031 | 0.038 | yes |
| ens_v1 | regions | 0.200 | 0.100 | 0.180 | 1.000 | 1.000 | 0.067 | 0.058 | 0.076 | yes |
| ens_v1 | strict | 0.200 | 0.100 | -0.370 | 1.000 | 1.000 | 0.067 | 0.058 | 0.076 | yes |
| ens_v1 | regions | 0.200 | 0.200 | 0.180 | 1.000 | 1.000 | 0.067 | 0.058 | 0.076 | yes |
| ens_v1 | strict | 0.200 | 0.200 | -0.370 | 1.000 | 1.000 | 0.067 | 0.058 | 0.076 | yes |
| ens_v1 | regions | 0.300 | 0.050 | 0.180 | 1.000 | 1.000 | 0.024 | 0.018 | 0.030 | yes |
| ens_v1 | strict | 0.300 | 0.050 | -0.370 | 1.000 | 1.000 | 0.024 | 0.018 | 0.030 | yes |
| ens_v1 | regions | 0.300 | 0.100 | 0.180 | 1.000 | 1.000 | 0.024 | 0.018 | 0.030 | yes |
| ens_v1 | strict | 0.300 | 0.100 | -0.370 | 1.000 | 1.000 | 0.024 | 0.018 | 0.030 | yes |
| ens_v1 | regions | 0.300 | 0.200 | 0.180 | 1.000 | 1.000 | 0.024 | 0.018 | 0.030 | yes |
| ens_v1 | strict | 0.300 | 0.200 | -0.370 | 1.000 | 1.000 | 0.024 | 0.018 | 0.030 | yes |


## Breakdown at the headline point

| Kind | Group | Regions | Bad share | Yield | FAR | FAR lo | FAR hi | FAR ≤ α |
|---|---|---|---|---|---|---|---|---|
| acquisition | other | 4,656 | 0.042 | 0.967 | 0.010 | 0.006 | 0.014 | yes |
| acquisition | photo | 12,320 | 0.264 | 0.811 | 0.094 | 0.088 | 0.101 | yes |
| acquisition | scan | 13,888 | 0.269 | 0.811 | 0.100 | 0.093 | 0.108 | **no** |
| artifact_tag | generated | 4,656 | 0.042 | 0.967 | 0.010 | 0.006 | 0.014 | yes |
| artifact_tag | grayscale | 6,944 | 0.263 | 0.817 | 0.101 | 0.092 | 0.109 | **no** |
| artifact_tag | green_grid | 2,336 | 0.041 | 0.967 | 0.009 | 0.005 | 0.014 | yes |
| artifact_tag | mould | 6,864 | 0.328 | 0.764 | 0.122 | 0.110 | 0.134 | **no** |
| artifact_tag | perspective | 12,320 | 0.264 | 0.811 | 0.094 | 0.088 | 0.101 | yes |
| artifact_tag | rotation | 6,976 | 0.336 | 0.761 | 0.127 | 0.118 | 0.138 | **no** |
| artifact_tag | screen | 3,056 | 0.067 | 0.948 | 0.021 | 0.016 | 0.027 | yes |
| artifact_tag | stain | 2,352 | 0.192 | 0.878 | 0.080 | 0.069 | 0.093 | yes |
| artifact_tag | wrinkle | 2,352 | 0.192 | 0.878 | 0.080 | 0.069 | 0.093 | yes |
| artifact_tag | (none) | 4,640 | 0.241 | 0.831 | 0.087 | 0.079 | 0.096 | yes |


Worst groups by realised FAR: acquisition **scan** FAR 0.100 (0.093–0.108), yield 0.811; artifact_tag **rotation** FAR 0.127 (0.118–0.138), yield 0.761. The guarantee is marginal over the test population, not per group.


## Ranking and detection

| Scorer | Subset | Regions | Spearman ρ | AUROC 0.05 | AUROC 0.1 | AUROC 0.2 |
|---|---|---|---|---|---|---|
| ens_v1_m0 | all | 30,864 | 0.985 | 0.992 | 0.994 | 0.996 |
| ens_v1_m0 | gain_off_5pct | 25,468 | 0.985 | 0.991 | 0.993 | 0.995 |
| baseline1 | all | 30,864 | 0.761 | 0.860 | 0.864 | 0.919 |
| baseline1 | gain_off_5pct | 25,468 | 0.726 | 0.846 | 0.851 | 0.910 |
| baseline2 | all | 30,864 | -0.099 | 0.452 | 0.507 | 0.590 |
| baseline2 | gain_off_5pct | 25,468 | -0.045 | 0.467 | 0.520 | 0.599 |
| abl_image_only | all | 30,864 | 0.971 | 0.985 | 0.987 | 0.987 |
| abl_image_only | gain_off_5pct | 25,468 | 0.970 | 0.984 | 0.985 | 0.985 |
| abl_no_grid | all | 30,864 | 0.984 | 0.991 | 0.994 | 0.995 |
| abl_no_grid | gain_off_5pct | 25,468 | 0.983 | 0.990 | 0.993 | 0.994 |
| ens_v1 | all | 30,864 | 0.987 | 0.993 | 0.995 | 0.996 |
| ens_v1 | gain_off_5pct | 25,468 | 0.987 | 0.992 | 0.994 | 0.995 |


## Localisation (map head)

| Scorer | τ | Bad regions | Hit rate | Random slice |
|---|---|---|---|---|
| abl_image_only | 0.050 | 14,855 | 0.994 | 0.292 |
| abl_image_only | 0.100 | 7,181 | 0.979 | 0.245 |
| abl_image_only | 0.200 | 2,065 | 0.970 | 0.240 |
| abl_no_grid | 0.050 | 14,855 | 0.996 | 0.292 |
| abl_no_grid | 0.100 | 7,181 | 0.984 | 0.245 |
| abl_no_grid | 0.200 | 2,065 | 0.978 | 0.240 |
| ens_v1 | 0.050 | 14,855 | 0.996 | 0.292 |
| ens_v1 | 0.100 | 7,181 | 0.986 | 0.245 |
| ens_v1 | 0.200 | 2,065 | 0.981 | 0.240 |


## Error bound coverage (target 0.90)

| Scorer | Subset | Regions | Coverage | Median bound | Median error |
|---|---|---|---|---|---|
| ens_v1_m0 | all | 30,864 | 0.911 | 0.055 | 0.048 |
| ens_v1_m0 | accepted | 25,780 | 0.912 | 0.045 | 0.039 |
| ens_v1_m0 | flagged | 5,084 | 0.908 | 0.209 | 0.183 |
| baseline1 | all | 30,864 | 0.907 | 0.110 | 0.048 |
| baseline1 | accepted | 21,469 | 0.915 | 0.087 | 0.033 |
| baseline1 | flagged | 9,395 | 0.888 | 0.207 | 0.111 |
| baseline2 | all | 30,864 | 0.916 | 0.275 | 0.048 |
| baseline2 | flagged | 30,864 | 0.916 | 0.275 | 0.048 |
| abl_image_only | all | 30,864 | 0.912 | 0.057 | 0.048 |
| abl_image_only | accepted | 25,730 | 0.914 | 0.047 | 0.039 |
| abl_image_only | flagged | 5,134 | 0.898 | 0.210 | 0.181 |
| abl_no_grid | all | 30,864 | 0.906 | 0.055 | 0.048 |
| abl_no_grid | accepted | 25,795 | 0.905 | 0.046 | 0.039 |
| abl_no_grid | flagged | 5,069 | 0.912 | 0.206 | 0.183 |
| ens_v1 | all | 30,864 | 0.908 | 0.054 | 0.048 |
| ens_v1 | accepted | 25,756 | 0.909 | 0.045 | 0.039 |
| ens_v1 | flagged | 5,108 | 0.903 | 0.204 | 0.183 |


## Error anatomy (bad regions at τ = 0.1 mV)

| Scorer | Grouping | Kind | Bad regions | Share | Flagged share | Median error | Median error, missed |
|---|---|---|---|---|---|---|---|
| ens_v1_m0 | contract | scale | 7,093 | 0.988 | 0.703 | 0.156 | 0.113 |
| ens_v1_m0 | contract | timing | 14 | 0.002 | 0.857 | 0.135 | 0.118 |
| ens_v1_m0 | contract | shape | 74 | 0.010 | 0.500 | 0.126 | 0.118 |
| ens_v1_m0 | shape_checked | scale | 515 | 0.072 | 0.456 | 0.122 | 0.111 |
| ens_v1_m0 | shape_checked | timing | 2,047 | 0.285 | 0.794 | 0.177 | 0.114 |
| ens_v1_m0 | shape_checked | shape | 4,619 | 0.643 | 0.688 | 0.152 | 0.114 |
| baseline1 | contract | scale | 7,093 | 0.988 | 0.716 | 0.156 | 0.127 |
| baseline1 | contract | timing | 14 | 0.002 | 0.714 | 0.135 | 0.135 |
| baseline1 | contract | shape | 74 | 0.010 | 0.784 | 0.126 | 0.114 |
| baseline1 | shape_checked | scale | 515 | 0.072 | 0.907 | 0.122 | 0.117 |
| baseline1 | shape_checked | timing | 2,047 | 0.285 | 0.592 | 0.177 | 0.138 |
| baseline1 | shape_checked | shape | 4,619 | 0.643 | 0.750 | 0.152 | 0.121 |
| baseline2 | contract | scale | 7,093 | 0.988 | 1.000 | 0.156 | — |
| baseline2 | contract | timing | 14 | 0.002 | 1.000 | 0.135 | — |
| baseline2 | contract | shape | 74 | 0.010 | 1.000 | 0.126 | — |
| baseline2 | shape_checked | scale | 515 | 0.072 | 1.000 | 0.122 | — |
| baseline2 | shape_checked | timing | 2,047 | 0.285 | 1.000 | 0.177 | — |
| baseline2 | shape_checked | shape | 4,619 | 0.643 | 1.000 | 0.152 | — |
| abl_image_only | contract | scale | 7,093 | 0.988 | 0.703 | 0.156 | 0.114 |
| abl_image_only | contract | timing | 14 | 0.002 | 0.643 | 0.135 | 0.123 |
| abl_image_only | contract | shape | 74 | 0.010 | 0.541 | 0.126 | 0.119 |
| abl_image_only | shape_checked | scale | 515 | 0.072 | 0.470 | 0.122 | 0.112 |
| abl_image_only | shape_checked | timing | 2,047 | 0.285 | 0.787 | 0.177 | 0.115 |
| abl_image_only | shape_checked | shape | 4,619 | 0.643 | 0.689 | 0.152 | 0.114 |
| abl_no_grid | contract | scale | 7,093 | 0.988 | 0.703 | 0.156 | 0.113 |
| abl_no_grid | contract | timing | 14 | 0.002 | 0.500 | 0.135 | 0.131 |
| abl_no_grid | contract | shape | 74 | 0.010 | 0.432 | 0.126 | 0.117 |
| abl_no_grid | shape_checked | scale | 515 | 0.072 | 0.452 | 0.122 | 0.112 |
| abl_no_grid | shape_checked | timing | 2,047 | 0.285 | 0.782 | 0.177 | 0.115 |
| abl_no_grid | shape_checked | shape | 4,619 | 0.643 | 0.690 | 0.152 | 0.113 |
| ens_v1 | contract | scale | 7,093 | 0.988 | 0.708 | 0.156 | 0.113 |
| ens_v1 | contract | timing | 14 | 0.002 | 0.571 | 0.135 | 0.132 |
| ens_v1 | contract | shape | 74 | 0.010 | 0.500 | 0.126 | 0.116 |
| ens_v1 | shape_checked | scale | 515 | 0.072 | 0.454 | 0.122 | 0.111 |
| ens_v1 | shape_checked | timing | 2,047 | 0.285 | 0.801 | 0.177 | 0.113 |
| ens_v1 | shape_checked | shape | 4,619 | 0.643 | 0.692 | 0.152 | 0.113 |


## Digitizer quality before and after gating

| Gate | Regions | n | SNR median dB | SNR p10 dB | r median | r p10 | Share r < 0.9 |
|---|---|---|---|---|---|---|---|
| (none) | all | 30,864 | 8.480 | 0.582 | 0.928 | 0.535 | 0.426 |
| ens_v1_m0 | accepted | 25,780 | 9.972 | 2.228 | 0.949 | 0.694 | 0.326 |
| ens_v1_m0 | flagged | 5,084 | 1.215 | -1.716 | 0.592 | 0.138 | 0.941 |
| baseline1 | accepted | 21,469 | 9.738 | 1.331 | 0.946 | 0.619 | 0.358 |
| baseline1 | flagged | 9,395 | 5.472 | -0.069 | 0.854 | 0.406 | 0.583 |
| baseline2 | accepted | 0 | — | — | — | — | — |
| baseline2 | flagged | 30,864 | 8.480 | 0.582 | 0.928 | 0.535 | 0.426 |
| abl_image_only | accepted | 25,730 | 9.970 | 2.187 | 0.949 | 0.692 | 0.326 |
| abl_image_only | flagged | 5,134 | 1.271 | -1.723 | 0.597 | 0.137 | 0.932 |
| abl_no_grid | accepted | 25,795 | 9.978 | 2.219 | 0.949 | 0.694 | 0.326 |
| abl_no_grid | flagged | 5,069 | 1.203 | -1.724 | 0.591 | 0.135 | 0.942 |
| ens_v1 | accepted | 25,756 | 9.984 | 2.259 | 0.949 | 0.697 | 0.325 |
| ens_v1 | flagged | 5,108 | 1.199 | -1.734 | 0.591 | 0.128 | 0.943 |


## Limb-lead repair (headline point)

623 flagged limb-lead regions on the test pages.

| Rebuilds | Leads | Median true error | Share ≤ τ | Bound holds | Digitizer's error | Improved |
|---|---|---|---|---|---|---|
| rebuildable | 262 | 0.136 | 0.218 | 0.897 | 0.148 | 0.683 |
| applied | 35 | 0.061 | 0.714 | 0.571 | 0.164 | 0.771 |
| not_applied | 227 | 0.139 | 0.141 | 0.947 | 0.147 | 0.670 |


## Runtime against evaluator (Stage 4 consistency)

| Run | Bundle | Calibrated | Pages | Leads | Match | Share |
|---|---|---|---|---|---|---|
| data/runtime_demo/out | v1-cuda | **no** | 12 | 156 | 156 | 1.000 |
| data/runtime_demo/out_mps | v1-mps | yes | 12 | 156 | 156 | 1.000 |


## Runtime

| Stage | Machine | Placement | Workers | Pages | Median s/page | p90 s/page |
|---|---|---|---|---|---|---|
| digitizer | cuda | gpu | 2 | 2,046 | 1.675 | 3.310 |
| inspector (batched scoring) | NVIDIA GeForce RTX 5090 | bf16 | — | 1,929 | 0.022 | — |
| digitizer | mps (ecgqg run) | hybrid | 1 | 12 | 2.744 | 15.882 |
| inspector (one page) | mps (ecgqg run) | hybrid | 1 | 12 | 0.993 | 2.611 |
| whole page | mps (ecgqg run) | hybrid | 1 | 12 | 3.772 | 18.731 |
| digitizer | mps (ecgqg run) | hybrid | 1 | 12 | 2.457 | 8.065 |
| inspector (one page) | mps (ecgqg run) | hybrid | 1 | 12 | 1.156 | 1.802 |
| whole page | mps (ecgqg run) | hybrid | 1 | 12 | 3.644 | 9.761 |


## Figures

![fig1](figures/fig1_yield_vs_tau.png)

![fig2](figures/fig2_far_realised_vs_target.png)

![fig3](figures/fig3_breakdown.png)

![fig4](figures/fig4_overlays.png)

![fig5](figures/fig5_ablations.png)

![fig6](figures/fig6_pred_vs_true.png)

