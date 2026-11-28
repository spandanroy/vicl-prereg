# D1-A G0b summary

Episodes n=200, bootstrap resamples 2000 (clusters = episodes, BFA/CBF re-chosen per resample).

## Decision (BOTH, pooled over 9 unique seen shifted cells)

- (i) oracle headroom: **True**; (ii) den < icl: **True**; (iv) den < BFA: **True**; (iii, reported) oracle <= .9 BFA: True; den < CBF: False
- Outcome: G0b PASSES (shift detection expected: den does not beat CBF): write the selector-stage plan (RESERVE).
- Clean floor: {"oracle_over_icl_clean": [0.8847081809718291, 0.8184415435468863, 0.9433365232621811], "oracle_over_bfa_clean": [0.8937245299564822, 0.8475163596804082, 0.9492991382260753], "floor_adjusted_oracle_over_icl": -0.35444284668191917}

| quantity | point [95% CI] |
|---|---|
| err_icl | 0.3319 [0.3002, 0.3636] |
| err_oracle | 0.1760 [0.1518, 0.2027] |
| err_bfa | 0.3046 [0.2731, 0.3344] |
| err_cbf | 0.2293 [0.1981, 0.2607] |
| err_den | 0.2316 [0.2020, 0.2638] |
| oracle_over_icl | 0.5303 [0.4896, 0.5718] |
| oracle_over_bfa | 0.5779 [0.5407, 0.6183] |
| bfa_minus_icl | -0.0273 [-0.0362, -0.0197] |
| den_minus_icl | -0.1003 [-0.1170, -0.0822] |
| den_minus_bfa | -0.0729 [-0.0855, -0.0586] |
| den_minus_cbf | 0.0023 [-0.0053, 0.0121] |
| bfa_share_of_oracle_gain | 0.1753 [0.1334, 0.2224] |
| cbf_share_of_oracle_gain | 0.6578 [0.5813, 0.7343] |
| den_share_of_oracle_gain | 0.6430 [0.5711, 0.7039] |

BFA point: `m_gamma`; oracle picks {"icl": 0.12, "r_gamma": 0.087, "r_dehaze": 0.089, "r_smooth": 0.124, "m_gamma": 0.186, "m_dehaze": 0.223, "m_smooth": 0.171}; den picks {"icl": 0.092, "r_gamma": 0.071, "r_dehaze": 0.072, "r_smooth": 0.152, "m_gamma": 0.204, "m_dehaze": 0.23, "m_smooth": 0.179}.

## Other pools

- both/seen_pool: icl 0.3319, oracle 0.1760, BFA 0.3046, CBF 0.2293, den 0.2316, den-icl -0.1003 [-0.1170, -0.0822], den-BFA -0.0729 [-0.0855, -0.0586]
- both/blur_pool: icl 0.4050, oracle 0.3572, BFA 0.4007, CBF 0.3999 (den n/a: no LOO for this pool)
- both/clean: icl 0.1442, oracle 0.1275, BFA 0.1427, CBF 0.1427, den 0.1415, den-icl -0.0027 [-0.0080, 0.0008], den-BFA -0.0012 [-0.0061, 0.0082]
- both/kind_dark: icl 0.3340, oracle 0.1907, BFA 0.2479, CBF 0.2479, den 0.2550, den-icl -0.0790 [-0.1007, -0.0564], den-BFA 0.0071 [-0.0081, 0.0213]
- both/kind_haze: icl 0.3286, oracle 0.1556, BFA 0.2117, CBF 0.2117, den 0.2103, den-icl -0.1182 [-0.1440, -0.0933], den-BFA -0.0014 [-0.0148, 0.0127]
- both/kind_noise: icl 0.3331, oracle 0.1816, BFA 0.2303, CBF 0.2284, den 0.2296, den-icl -0.1036 [-0.1301, -0.0780], den-BFA -0.0008 [-0.0122, 0.0123]
- query/seen_pool: icl 0.4480, oracle 0.2352, BFA 0.3601, CBF 0.2541 (den n/a: no LOO for this pool)
- query/blur_pool: icl 0.4907, oracle 0.4366, BFA 0.4854, CBF 0.4821 (den n/a: no LOO for this pool)

## Per-cell mean error (rows = cells)

### BOTH

| cell | icl | r_gamma | r_dehaze | r_smooth | m_gamma | m_dehaze | m_smooth | tta_flip | oracle | den | CBF action |
|---|---|---|---|---|---|---|---|---|---|---|---|
| clean | 0.144 | 0.145 | 0.163 | 0.143 | 0.146 | 0.150 | 0.149 | 0.140 | 0.128 | 0.141 | r_smooth |
| dark:0.05 | 0.192 | 0.236 | 0.257 | 0.203 | 0.176 | 0.246 | 0.206 | 0.186 | 0.137 | 0.185 | m_gamma |
| dark:0.018 | 0.273 | 0.313 | 0.348 | 0.290 | 0.228 | 0.365 | 0.296 | 0.271 | 0.154 | 0.226 | m_gamma |
| dark:0.005 | 0.536 | 0.443 | 0.536 | 0.585 | 0.340 | 0.536 | 0.591 | 0.545 | 0.281 | 0.355 | m_gamma |
| haze:0.95 | 0.181 | 0.181 | 0.274 | 0.189 | 0.181 | 0.171 | 0.191 | 0.173 | 0.111 | 0.134 | m_dehaze |
| haze:0.98 | 0.285 | 0.285 | 0.377 | 0.321 | 0.285 | 0.197 | 0.321 | 0.279 | 0.142 | 0.206 | m_dehaze |
| haze:0.99 | 0.520 | 0.520 | 0.392 | 0.564 | 0.520 | 0.267 | 0.569 | 0.521 | 0.213 | 0.291 | m_dehaze |
| noise:0.16 | 0.197 | 0.203 | 0.208 | 0.187 | 0.206 | 0.205 | 0.207 | 0.203 | 0.143 | 0.194 | r_smooth |
| noise:0.28 | 0.316 | 0.312 | 0.317 | 0.215 | 0.318 | 0.317 | 0.225 | 0.331 | 0.174 | 0.219 | r_smooth |
| noise:0.4 | 0.486 | 0.482 | 0.486 | 0.289 | 0.487 | 0.486 | 0.283 | 0.500 | 0.228 | 0.276 | m_smooth |
| blur:6 | 0.243 | 0.241 | 0.305 | 0.249 | 0.239 | 0.287 | 0.249 | 0.246 | 0.209 | - | m_gamma |
| blur:12 | 0.400 | 0.397 | 0.506 | 0.406 | 0.408 | 0.459 | 0.407 | 0.409 | 0.352 | - | r_gamma |
| blur:24 | 0.572 | 0.565 | 0.694 | 0.576 | 0.573 | 0.626 | 0.576 | 0.598 | 0.511 | - | r_gamma |

### QUERY

| cell | icl | r_gamma | r_dehaze | r_smooth | m_gamma | m_dehaze | m_smooth | tta_flip | oracle | den | CBF action |
|---|---|---|---|---|---|---|---|---|---|---|---|
| dark:0.05 | 0.266 | 0.196 | 0.327 | 0.290 | 0.199 | 0.317 | 0.305 | 0.268 | 0.172 | - | r_gamma |
| dark:0.018 | 0.500 | 0.277 | 0.535 | 0.548 | 0.277 | 0.563 | 0.573 | 0.516 | 0.243 | - | r_gamma |
| dark:0.005 | 0.911 | 0.417 | 0.911 | 0.936 | 0.419 | 0.934 | 0.945 | 0.923 | 0.413 | - | r_gamma |
| haze:0.95 | 0.227 | 0.227 | 0.173 | 0.244 | 0.226 | 0.176 | 0.245 | 0.223 | 0.146 | - | r_dehaze |
| haze:0.98 | 0.456 | 0.456 | 0.212 | 0.519 | 0.453 | 0.238 | 0.529 | 0.458 | 0.191 | - | r_dehaze |
| haze:0.99 | 0.847 | 0.847 | 0.316 | 0.884 | 0.832 | 0.331 | 0.889 | 0.857 | 0.301 | - | r_dehaze |
| noise:0.16 | 0.198 | 0.199 | 0.204 | 0.203 | 0.202 | 0.216 | 0.205 | 0.199 | 0.182 | - | icl |
| noise:0.28 | 0.263 | 0.257 | 0.265 | 0.229 | 0.259 | 0.317 | 0.227 | 0.274 | 0.213 | - | m_smooth |
| noise:0.4 | 0.364 | 0.370 | 0.364 | 0.272 | 0.373 | 0.410 | 0.272 | 0.379 | 0.256 | - | m_smooth |
| blur:6 | 0.244 | 0.245 | 0.294 | 0.246 | 0.247 | 0.271 | 0.240 | 0.248 | 0.190 | - | m_smooth |
| blur:12 | 0.437 | 0.435 | 0.525 | 0.439 | 0.444 | 0.515 | 0.438 | 0.455 | 0.390 | - | r_gamma |
| blur:24 | 0.791 | 0.777 | 0.861 | 0.792 | 0.772 | 0.858 | 0.802 | 0.810 | 0.730 | - | m_gamma |

## tta_flip (seen pool mean error)

{"both": {"seen_pool_err": 0.3344346731901169, "icl_seen_pool_err": 0.3318977968560325}, "query": {"seen_pool_err": 0.45529352956347996, "icl_seen_pool_err": 0.4480399903323915}}

## Severity

```
{"dark": {"1": 0.05, "2": 0.018, "3": 0.005}, "haze": {"1": 0.95, "2": 0.98, "3": 0.99}, "noise": {"1": 0.16, "2": 0.28, "3": 0.4}, "blur": {"1": 6, "2": 12, "3": 24}}
[]
```

Clean anchor IoU 0.8783 vs paper one-shot 85.6.

## Cost

```
{"cheap_set_canvas_forward_ratio": {"icl": 1.0, "r_gamma": 1.0, "r_dehaze": 1.0, "r_smooth": 1.0, "m_gamma": 1.0, "m_dehaze": 1.0, "m_smooth": 1.0}, "tta_flip_ratio": 2.0, "den_total_icl_units": 15.0, "den_loo_note": "21 LOO groups of k=2 prompts vs icl k=3: 14 icl-units by prompt-forward count", "den_total_ms_measured": 4104.599594116211, "icl_ms": 251.58580017089844, "den_over_icl_measured": 16.31490963054361}
{"icl": 251.58580017089844, "r_gamma": 252.76705932617188, "r_dehaze": 254.05029296875, "r_smooth": 253.15956115722656, "m_gamma": 252.83355712890625, "m_dehaze": 253.56637573242188, "m_smooth": 252.79774475097656, "tta_flip": 505.0155029296875, "den_loo_one_action": 550.4305419921875}
```