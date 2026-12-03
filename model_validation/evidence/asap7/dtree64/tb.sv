`timescale 1ns/1ps
module tb;
    localparam int N = 264;
    logic clk = 0, rst_n = 0, in_valid = 0;
    logic [511:0] a, b;
    logic [15:0] y;
    logic out_valid;
    logic [511:0] av [0:N-1], bv [0:N-1];
    logic [15:0] expected [0:N-1], actual [0:N-1];
    integer i, actual_count;
    bf16_dtree64 dut (.*);
    always #5 clk = ~clk;
    always @(posedge clk) begin
        #1;
        if (out_valid) begin
            actual[actual_count] = y;
            actual_count = actual_count + 1;
        end
    end
    initial begin
        actual_count = 0;
        $readmemh("/home/yunhao.ma/ISA/simulator/JSA/model_validation/evidence/asap7/dtree64/a.hex", av);
        $readmemh("/home/yunhao.ma/ISA/simulator/JSA/model_validation/evidence/asap7/dtree64/b.hex", bv);
        $readmemh("/home/yunhao.ma/ISA/simulator/JSA/model_validation/evidence/asap7/dtree64/expected.hex", expected);
        repeat (2) @(posedge clk); rst_n = 1;
        for (i = 0; i < N; i = i + 1) begin
            @(negedge clk); a = av[i]; b = bv[i]; in_valid = 1;
        end
        @(negedge clk); in_valid = 0;
        repeat (10) @(posedge clk);
        if (actual_count != N) begin
            $display("DTREE COUNT MISMATCH got=%0d expected=%0d", actual_count, N);
            $fatal(1);
        end
        for (i = 0; i < N; i = i + 1) begin
            if (actual[i] !== expected[i]) begin
                $display("DTREE MISMATCH index=%0d got=%h expected=%h", i, actual[i], expected[i]);
                $fatal(1);
            end
        end
        $display("PASS %0d D-tree operations at II=1", N);
        $finish;
    end
endmodule
