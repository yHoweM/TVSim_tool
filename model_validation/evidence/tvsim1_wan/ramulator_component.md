# Ramulator LPDDR5 component validation

- Requests per pattern: 16
- Transaction width: 32 B
- tCK: 1.25 ns
- Deterministic replay: True
- Sequential mean request latency: 58.50 cycles
- Conflict-stress mean request latency: 396.00 cycles

This proves the in-process request/tick/callback path. It does not establish HBF
command accuracy, end-to-end memory MAPE, or an application-level refresh bottleneck.
