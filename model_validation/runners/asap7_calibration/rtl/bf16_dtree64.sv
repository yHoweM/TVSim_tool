// 64-lane FP8 dot-product tree with BF16 products and reduction.
// One registered FP8-multiplier level plus six registered BF16-adder levels:
// seven-cycle latency, II=1. Data registers are not reset; valid state is.
module bf16_dtree64 (
    input  logic         clk,
    input  logic         rst_n,
    input  logic         in_valid,
    input  logic [511:0] a,
    input  logic [511:0] b,
    output logic [15:0]  y,
    output logic         out_valid
);
    logic [15:0] product [0:63];
    logic [15:0] level1 [0:31];
    logic [15:0] level2 [0:15];
    logic [15:0] level3 [0:7];
    logic [15:0] level4 [0:3];
    logic [15:0] level5 [0:1];
    logic [15:0] level6;
    logic [15:0] add1 [0:31];
    logic [15:0] add2 [0:15];
    logic [15:0] add3 [0:7];
    logic [15:0] add4 [0:3];
    logic [15:0] add5 [0:1];
    logic [15:0] add6;
    logic [6:0] valid_pipe;

    genvar g;
    generate
        for (g = 0; g < 64; g = g + 1) begin : multipliers
            fp8_e4m3_mul_bf16 unit (
                .clk(clk), .a(a[8*g +: 8]), .b(b[8*g +: 8]), .y(product[g])
            );
        end
        for (g = 0; g < 32; g = g + 1) begin : reduce1
            bf16_add_comb unit (.a(product[2*g]), .b(product[2*g+1]), .y(add1[g]));
            always_ff @(posedge clk) level1[g] <= add1[g];
        end
        for (g = 0; g < 16; g = g + 1) begin : reduce2
            bf16_add_comb unit (.a(level1[2*g]), .b(level1[2*g+1]), .y(add2[g]));
            always_ff @(posedge clk) level2[g] <= add2[g];
        end
        for (g = 0; g < 8; g = g + 1) begin : reduce3
            bf16_add_comb unit (.a(level2[2*g]), .b(level2[2*g+1]), .y(add3[g]));
            always_ff @(posedge clk) level3[g] <= add3[g];
        end
        for (g = 0; g < 4; g = g + 1) begin : reduce4
            bf16_add_comb unit (.a(level3[2*g]), .b(level3[2*g+1]), .y(add4[g]));
            always_ff @(posedge clk) level4[g] <= add4[g];
        end
        for (g = 0; g < 2; g = g + 1) begin : reduce5
            bf16_add_comb unit (.a(level4[2*g]), .b(level4[2*g+1]), .y(add5[g]));
            always_ff @(posedge clk) level5[g] <= add5[g];
        end
    endgenerate

    bf16_add_comb reduce6 (.a(level5[0]), .b(level5[1]), .y(add6));
    always_ff @(posedge clk) level6 <= add6;

    always_ff @(posedge clk) begin
        if (!rst_n) valid_pipe <= 0;
        else valid_pipe <= {valid_pipe[5:0], in_valid};
    end
    assign y = level6;
    assign out_valid = valid_pipe[6];
endmodule
