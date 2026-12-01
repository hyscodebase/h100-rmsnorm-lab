# Static compilation evidence

Post-hoc textual PTX instruction-site inventory from the closed pilot. Counts are static compiler-representation sites, not executed instructions, cycles, FLOPs, memory transactions, occupancy or causal performance explanations.

|Artifact|Compiled warps|Physical registers/thread|Spills|PTX thread directive|Textual PTX sites|
|---|---:|---:|---:|---|---:|
|packing_four|4|56|0|.reqntid [128]|390|
|candidate|2|96|0|.reqntid [64]|746|
|reset|8|18|0|.reqntid [256]|25|

Physical register/spill values come from the actual compiled-kernel metadata, not PTX virtual-register declarations. The declared PTX thread count agrees with the compiled metadata. The simple parser counts instruction lines once, including predicated/branch sites; loops, active lanes, compiler lowering, vector widths and data-dependent execution are not expanded. No comparison with a C instruction trace is implied. The frozen runtime/source, measured work and engineering decision are unchanged.
