// 2048-bit BF16 vector-lane area/timing probe.
// Elementwise operations have two registered cycles and II=1. Reduction uses a
// dedicated seven-stage tree. MAC is multiply-then-add with two BF16 roundings.
module bf16_vector_lane #(
    parameter integer ELEMS = 128
) (
    input  logic clk,
    input  logic rst_n,
    input  logic in_valid,
    input  logic [2:0] op,
    input  logic [ELEMS*8-1:0] fp8_a,
    input  logic [ELEMS*16-1:0] a,
    input  logic [ELEMS*16-1:0] b,
    output logic [ELEMS*16-1:0] y,
    output logic y_valid,
    output logic [15:0] reduce_y,
    output logic reduce_valid
);
    localparam OP_ADD = 0, OP_MUL = 1, OP_MAX = 2, OP_MAC = 3;
    localparam OP_REDUCE = 4, OP_FP8_CONVERT = 5;

    logic [ELEMS*16-1:0] a_reg, b_reg;
    logic [ELEMS*8-1:0] fp8_a_reg;
    logic [2:0] op_reg, op_execute;
    logic element_valid, execute_valid, reduce_input_valid;
    logic [ELEMS*16-1:0] add_y, mul_y, max_y, convert_y, mac_y;
    logic [ELEMS*16-1:0] add_reg, mul_reg, max_reg, convert_reg, mac_mul_reg;

    genvar g;
    generate
        for (g = 0; g < ELEMS; g = g + 1) begin : elementwise
            bf16_add_comb add_unit (
                .a(a_reg[16*g +: 16]), .b(b_reg[16*g +: 16]),
                .y(add_y[16*g +: 16])
            );
            bf16_mul_comb mul_unit (
                .a(a_reg[16*g +: 16]), .b(b_reg[16*g +: 16]),
                .y(mul_y[16*g +: 16])
            );
            bf16_max_comb max_unit (
                .a(a_reg[16*g +: 16]), .b(b_reg[16*g +: 16]),
                .y(max_y[16*g +: 16])
            );
            bf16_add_comb mac_add_unit (
                .a(mac_mul_reg[16*g +: 16]), .b(y[16*g +: 16]),
                .y(mac_y[16*g +: 16])
            );
            fp8_e4m3_to_bf16_comb convert_unit (
                .a(fp8_a_reg[8*g +: 8]), .y(convert_y[16*g +: 16])
            );
        end
    endgenerate

    // A registered multiply/result stage cuts the MAC path at 500 MHz. The
    // accumulate stage can still accept one MAC per cycle: each edge consumes
    // the y value produced by the preceding MAC before updating y again.
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            y_valid <= 0;
            element_valid <= 0;
            execute_valid <= 0;
            reduce_input_valid <= 0;
        end else begin
            element_valid <= in_valid && (op != OP_REDUCE);
            execute_valid <= element_valid;
            reduce_input_valid <= in_valid && (op == OP_REDUCE);
            y_valid <= execute_valid;
            if (in_valid) begin
                a_reg <= a;
                b_reg <= b;
                fp8_a_reg <= fp8_a;
                op_reg <= op;
            end
            if (element_valid) begin
                add_reg <= add_y;
                mul_reg <= mul_y;
                max_reg <= max_y;
                convert_reg <= convert_y;
                mac_mul_reg <= mul_y;
                op_execute <= op_reg;
            end
            if (execute_valid) begin
                case (op_execute)
                    OP_ADD: y <= add_reg;
                    OP_MUL: y <= mul_reg;
                    OP_MAX: y <= max_reg;
                    OP_MAC: y <= mac_y;
                    OP_FP8_CONVERT: y <= convert_reg;
                    default: y <= y;
                endcase
            end
        end
    end

    // Seven explicitly registered levels for the 128-element reduction tree.
    logic [15:0] r0 [0:ELEMS-1];
    logic [15:0] r1 [0:63];
    logic [15:0] r2 [0:31];
    logic [15:0] r3 [0:15];
    logic [15:0] r4 [0:7];
    logic [15:0] r5 [0:3];
    logic [15:0] r6 [0:1];
    logic [15:0] r7;
    logic [7:0] reduce_pipe_valid;

    always_ff @(posedge clk) begin
        if (!rst_n) reduce_pipe_valid <= 0;
        else reduce_pipe_valid <= {reduce_pipe_valid[6:0], reduce_input_valid};
    end

    generate
        for (g = 0; g < ELEMS; g = g + 1) begin : reduce_input
            always_ff @(posedge clk) r0[g] <= a_reg[16*g +: 16];
        end
        for (g = 0; g < 64; g = g + 1) begin : reduce_l1
            logic [15:0] value;
            bf16_add_comb unit (.a(r0[2*g]), .b(r0[2*g+1]), .y(value));
            always_ff @(posedge clk) r1[g] <= value;
        end
        for (g = 0; g < 32; g = g + 1) begin : reduce_l2
            logic [15:0] value;
            bf16_add_comb unit (.a(r1[2*g]), .b(r1[2*g+1]), .y(value));
            always_ff @(posedge clk) r2[g] <= value;
        end
        for (g = 0; g < 16; g = g + 1) begin : reduce_l3
            logic [15:0] value;
            bf16_add_comb unit (.a(r2[2*g]), .b(r2[2*g+1]), .y(value));
            always_ff @(posedge clk) r3[g] <= value;
        end
        for (g = 0; g < 8; g = g + 1) begin : reduce_l4
            logic [15:0] value;
            bf16_add_comb unit (.a(r3[2*g]), .b(r3[2*g+1]), .y(value));
            always_ff @(posedge clk) r4[g] <= value;
        end
        for (g = 0; g < 4; g = g + 1) begin : reduce_l5
            logic [15:0] value;
            bf16_add_comb unit (.a(r4[2*g]), .b(r4[2*g+1]), .y(value));
            always_ff @(posedge clk) r5[g] <= value;
        end
        for (g = 0; g < 2; g = g + 1) begin : reduce_l6
            logic [15:0] value;
            bf16_add_comb unit (.a(r5[2*g]), .b(r5[2*g+1]), .y(value));
            always_ff @(posedge clk) r6[g] <= value;
        end
    endgenerate

    logic [15:0] reduce_last;
    bf16_add_comb reduce_l7 (.a(r6[0]), .b(r6[1]), .y(reduce_last));
    always_ff @(posedge clk) r7 <= reduce_last;
    assign reduce_y = r7;
    assign reduce_valid = reduce_pipe_valid[7];
endmodule
