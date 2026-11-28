# D1-A G0 summary

Episodes n=200, bootstrap resamples 2000 (clusters = episodes, BFA/CBF re-chosen per resample).

## Decision (BOTH, pooled over 4 unique seen shifted cells)

- (i) oracle headroom: **True**; (ii) den reachable: **True**; (iii) beyond BFA: **True**
- Outcome: G0 PASSES: write the selector-stage plan (RESERVE block).

| quantity | point [95% CI] |
|---|---|
| err_icl | 0.1690 [0.1438, 0.1970] |
| err_oracle | 0.1105 [0.0916, 0.1318] |
| err_bfa | 0.1473 [0.1217, 0.1747] |
| err_cbf | 0.1368 [0.1134, 0.1614] |
| err_den | 0.1470 [0.1233, 0.1723] |
| oracle_over_icl | 0.6538 [0.5927, 0.7142] |
| oracle_over_bfa | 0.7500 [0.6880, 0.8121] |
| bfa_minus_icl | -0.0217 [-0.0360, -0.0067] |
| den_minus_icl | -0.0221 [-0.0336, -0.0115] |
| den_minus_bfa | -0.0004 [-0.0087, 0.0086] |
| bfa_share_of_oracle_gain | 0.3704 [0.1349, 0.5524] |
| cbf_share_of_oracle_gain | 0.5500 [0.3695, 0.7073] |
| den_share_of_oracle_gain | 0.3769 [0.2177, 0.5133] |

BFA point: `r_smooth`; oracle picks {"icl": 0.115, "r_gamma": 0.065, "r_dehaze": 0.074, "r_smooth": 0.21, "m_gamma": 0.133, "m_dehaze": 0.188, "m_smooth": 0.216}; den picks {"icl": 0.106, "r_gamma": 0.072, "r_dehaze": 0.069, "r_smooth": 0.249, "m_gamma": 0.125, "m_dehaze": 0.164, "m_smooth": 0.215}.

## Other pools

- both/seen_pool: icl 0.1690, oracle 0.1105, BFA 0.1473, CBF 0.1368, den 0.1470, den-icl -0.0221 [-0.0336, -0.0115]
- both/blur_pool: icl 0.2090, oracle 0.1750, BFA 0.2087, CBF 0.2087 (den n/a: no LOO for this pool)
- both/clean: icl 0.1158, oracle 0.1011, BFA 0.1090, CBF 0.1090, den 0.1105, den-icl -0.0053 [-0.0165, 0.0017]
- query/seen_pool: icl 0.1600, oracle 0.1190, BFA 0.1430, CBF 0.1266 (den n/a: no LOO for this pool)
- query/blur_pool: icl 0.2261, oracle 0.1776, BFA 0.2218, CBF 0.2218 (den n/a: no LOO for this pool)

## Per-cell mean error (rows = cells)

### BOTH

| cell | icl | r_gamma | r_dehaze | r_smooth | m_gamma | m_dehaze | m_smooth | tta_flip | oracle | den | CBF action |
|---|---|---|---|---|---|---|---|---|---|---|---|
| clean | 0.116 | 0.117 | 0.115 | 0.117 | 0.120 | 0.109 | 0.119 | 0.113 | 0.101 | 0.110 | m_dehaze |
| dark:0.12 | 0.136 | 0.145 | 0.169 | 0.145 | 0.121 | 0.156 | 0.147 | 0.129 | 0.097 | 0.125 | m_gamma |
| haze:0.8 | 0.118 | 0.118 | 0.181 | 0.129 | 0.118 | 0.111 | 0.131 | 0.112 | 0.093 | 0.136 | m_dehaze |
| noise:0.16 | 0.172 | 0.167 | 0.178 | 0.134 | 0.168 | 0.179 | 0.149 | 0.173 | 0.115 | 0.143 | r_smooth |
| noise:0.24 | 0.250 | 0.246 | 0.254 | 0.181 | 0.251 | 0.257 | 0.187 | 0.267 | 0.136 | 0.185 | r_smooth |
| blur:6 | 0.209 | 0.210 | 0.306 | 0.211 | 0.209 | 0.256 | 0.210 | 0.220 | 0.175 | - | m_gamma |

### QUERY

| cell | icl | r_gamma | r_dehaze | r_smooth | m_gamma | m_dehaze | m_smooth | tta_flip | oracle | den | CBF action |
|---|---|---|---|---|---|---|---|---|---|---|---|
| dark:0.12 | 0.150 | 0.111 | 0.171 | 0.149 | 0.112 | 0.167 | 0.158 | 0.153 | 0.101 | - | r_gamma |
| haze:0.8 | 0.129 | 0.129 | 0.107 | 0.136 | 0.122 | 0.109 | 0.126 | 0.122 | 0.100 | - | r_dehaze |
| noise:0.16 | 0.154 | 0.152 | 0.156 | 0.127 | 0.153 | 0.172 | 0.126 | 0.156 | 0.120 | - | m_smooth |
| noise:0.24 | 0.208 | 0.211 | 0.207 | 0.169 | 0.206 | 0.245 | 0.162 | 0.214 | 0.155 | - | m_smooth |
| blur:6 | 0.226 | 0.239 | 0.255 | 0.228 | 0.239 | 0.241 | 0.222 | 0.222 | 0.178 | - | m_smooth |

## tta_flip (seen pool mean error)

{"both": {"seen_pool_err": 0.17023088037967682, "icl_seen_pool_err": 0.16902735270559788}, "query": {"seen_pool_err": 0.1612536534667015, "icl_seen_pool_err": 0.16004179790616035}}

## Severity

```
{"dark": {"1": 0.12, "2": 0.12, "3": 0.12}, "haze": {"1": 0.8, "2": 0.8, "3": 0.8}, "noise": {"1": 0.16, "2": 0.24, "3": 0.24}, "blur": {"1": 6, "2": 6, "3": 6}}
["dark severity 1: target drop 0.05 not reached (max drop 0.027); using largest grid value 0.12", "dark severity 2: target drop 0.15 not reached (max drop 0.027); using largest grid value 0.12", "dark severity 3: target drop 0.30 not reached (max drop 0.027); using largest grid value 0.12", "dark: duplicate severities {'1': 0.12, '2': 0.12, '3': 0.12} (kept; cells pooled once)", "haze severity 1: target drop 0.05 not reached (max drop 0.008); using largest grid value 0.8", "haze severity 2: target drop 0.15 not reached (max drop 0.008); using largest grid value 0.8", "haze severity 3: target drop 0.30 not reached (max drop 0.008); using largest grid value 0.8", "haze: duplicate severities {'1': 0.8, '2': 0.8, '3': 0.8} (kept; cells pooled once)", "noise severity 2: target drop 0.15 not reached (max drop 0.121); using largest grid value 0.24", "noise severity 3: target drop 0.30 not reached (max drop 0.121); using largest grid value 0.24", "noise: duplicate severities {'1': 0.16, '2': 0.24, '3': 0.24} (kept; cells pooled once)", "blur severity 2: target drop 0.15 not reached (max drop 0.082); using largest grid value 6", "blur severity 3: target drop 0.30 not reached (max drop 0.082); using largest grid value 6", "blur: duplicate severities {'1': 6, '2': 6, '3': 6} (kept; cells pooled once)"]
```

Clean anchor IoU 0.8786 vs paper one-shot 85.6.

## Cost

```
{"cheap_set_canvas_forward_ratio": {"icl": 1.0, "r_gamma": 1.0, "r_dehaze": 1.0, "r_smooth": 1.0, "m_gamma": 1.0, "m_dehaze": 1.0, "m_smooth": 1.0}, "tta_flip_ratio": 2.0, "den_total_icl_units": 15.0, "den_loo_note": "21 LOO groups of k=2 prompts vs icl k=3: 14 icl-units by prompt-forward count", "den_total_ms_measured": 3689.9942626953125, "icl_ms": 231.8626708984375, "den_over_icl_measured": 15.914568086346403}
{"icl": 231.8626708984375, "r_gamma": 232.4481201171875, "r_dehaze": 233.57369995117188, "r_smooth": 232.73477172851562, "m_gamma": 232.62644958496094, "m_dehaze": 233.4522247314453, "m_smooth": 232.54783630371094, "tta_flip": 464.05902099609375, "den_loo_one_action": 494.018798828125}
```