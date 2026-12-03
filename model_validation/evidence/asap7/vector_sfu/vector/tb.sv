`timescale 1ns/1ps
module tb;
    localparam int N = 48;
    localparam int M = 8;
    logic clk = 0, rst_n = 0, in_valid = 0, mac_active = 0;
    logic [2:0] op;
    logic [1023:0] fp8_a;
    logic [2047:0] a, b, y;
    logic y_valid, reduce_valid;
    logic [15:0] reduce_y;
    logic [2:0] ops [0:N-1];
    logic [1023:0] fp8s [0:N-1];
    logic [2047:0] av [0:N-1], bv [0:N-1], expected [0:N-1];
    logic [15:0] reduce_expected [0:N-1];
    logic [2047:0] mac_av [0:M-1], mac_bv [0:M-1];
    logic [2047:0] mac_expected [0:M-1], mac_actual [0:M-1];
    integer i, wait_cycles, mac_count;
    bf16_vector_lane dut (.*);
    always #5 clk = ~clk;
    always @(posedge clk) begin
        if (mac_active && y_valid) begin
            mac_actual[mac_count] = y;
            mac_count = mac_count + 1;
        end
    end
    initial begin
        mac_count = 0;
        $readmemh("/home/yunhao.ma/ISA/simulator/JSA/model_validation/evidence/asap7/vector_sfu/vector/ops.hex", ops);
        $readmemh("/home/yunhao.ma/ISA/simulator/JSA/model_validation/evidence/asap7/vector_sfu/vector/fp8.hex", fp8s);
        $readmemh("/home/yunhao.ma/ISA/simulator/JSA/model_validation/evidence/asap7/vector_sfu/vector/a.hex", av);
        $readmemh("/home/yunhao.ma/ISA/simulator/JSA/model_validation/evidence/asap7/vector_sfu/vector/b.hex", bv);
        $readmemh("/home/yunhao.ma/ISA/simulator/JSA/model_validation/evidence/asap7/vector_sfu/vector/expected.hex", expected);
        $readmemh("/home/yunhao.ma/ISA/simulator/JSA/model_validation/evidence/asap7/vector_sfu/vector/reduce_expected.hex", reduce_expected);
        $readmemh("/home/yunhao.ma/ISA/simulator/JSA/model_validation/evidence/asap7/vector_sfu/vector/mac_a.hex", mac_av);
        $readmemh("/home/yunhao.ma/ISA/simulator/JSA/model_validation/evidence/asap7/vector_sfu/vector/mac_b.hex", mac_bv);
        $readmemh("/home/yunhao.ma/ISA/simulator/JSA/model_validation/evidence/asap7/vector_sfu/vector/mac_expected.hex", mac_expected);
        repeat (2) @(posedge clk); rst_n = 1;
        for (i = 0; i < N; i = i + 1) begin
            @(negedge clk);
            op = ops[i]; fp8_a = fp8s[i]; a = av[i]; b = bv[i]; in_valid = 1;
            @(posedge clk); #1;
            @(negedge clk); in_valid = 0;
            if (ops[i] == 4) begin
                wait_cycles = 0;
                while (!reduce_valid && wait_cycles < 16) begin
                    @(posedge clk); #1; wait_cycles = wait_cycles + 1;
                end
                if (!reduce_valid || reduce_y !== reduce_expected[i]) begin
                    $display("REDUCE MISMATCH index=%0d got=%h expected=%h", i, reduce_y, reduce_expected[i]);
                    $fatal(1);
                end
            end else begin
                wait_cycles = 0;
                while (!y_valid && wait_cycles < 4) begin
                    @(posedge clk); #1; wait_cycles = wait_cycles + 1;
                end
                if (!y_valid || y !== expected[i]) begin
                    $display("VECTOR MISMATCH index=%0d op=%0d got=%h expected=%h", i, ops[i], y, expected[i]);
                    $fatal(1);
                end
            end
        end
        repeat (3) @(posedge clk); #1;
        mac_active = 1;
        for (i = 0; i < M; i = i + 1) begin
            @(negedge clk); op = 3; a = mac_av[i]; b = mac_bv[i]; in_valid = 1;
        end
        @(negedge clk); in_valid = 0;
        wait_cycles = 0;
        while (mac_count < M && wait_cycles < 16) begin
            @(posedge clk); #1; wait_cycles = wait_cycles + 1;
        end
        mac_active = 0;
        if (mac_count != M) begin
            $display("MAC STREAM COUNT MISMATCH got=%0d expected=%0d", mac_count, M);
            $fatal(1);
        end
        for (i = 0; i < M; i = i + 1) begin
            if (mac_actual[i] !== mac_expected[i]) begin
                $display("MAC STREAM MISMATCH index=%0d got=%h expected=%h", i, mac_actual[i], mac_expected[i]);
                $fatal(1);
            end
        end
        $display("PASS %0d vector operations plus %0d streamed MACs", N, M);
        $finish;
    end
endmodule
