`timescale 1ns/1ps
module tb;
    localparam int N = 1575;
    logic clk = 0, rst_n = 0, in_valid = 0;
    logic [1:0] op;
    logic [15:0] x, y;
    logic out_valid;
    logic [15:0] xv [0:N-1], expected [0:N-1], actual [0:N-1];
    logic [1:0] ops [0:N-1];
    integer i, actual_count;
    bf16_sfu_4stage dut (.*);
    always #5 clk = ~clk;
    always @(posedge clk) begin
        if (out_valid) begin
            actual[actual_count] = y;
            actual_count = actual_count + 1;
        end
    end
    initial begin
        actual_count = 0;
        $readmemh("/home/yunhao.ma/ISA/simulator/JSA/model_validation/evidence/asap7/vector_sfu/sfu4/x.hex", xv);
        $readmemh("/home/yunhao.ma/ISA/simulator/JSA/model_validation/evidence/asap7/vector_sfu/sfu4/ops.hex", ops);
        $readmemh("/home/yunhao.ma/ISA/simulator/JSA/model_validation/evidence/asap7/vector_sfu/sfu4/expected.hex", expected);
        repeat (2) @(posedge clk); rst_n = 1;
        for (i = 0; i < N; i = i + 1) begin
            @(negedge clk); x = xv[i]; op = ops[i]; in_valid = 1;
        end
        @(negedge clk); in_valid = 0;
        repeat (6) @(posedge clk);
        if (actual_count != N) begin
            $display("SFU COUNT MISMATCH got=%0d expected=%0d", actual_count, N);
            $fatal(1);
        end
        for (i = 0; i < N; i = i + 1) begin
            if (actual[i] !== expected[i]) begin
                $display("SFU MISMATCH index=%0d op=%0d x=%h got=%h expected=%h",
                         i, ops[i], xv[i], actual[i], expected[i]);
                $fatal(1);
            end
        end
        $display("PASS %0d SFU operations at II=1", N);
        $finish;
    end
endmodule
