// Integer synthesis smoke probe; not an FP8/BF16 arithmetic claim.
module add16 (
    input  logic [15:0] a,
    input  logic [15:0] b,
    output logic [16:0] y
);
    assign y = {1'b0, a} + {1'b0, b};
endmodule
