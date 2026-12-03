`timescale 1ns/1ps
module tb;
    localparam int N = 65536;
    
    logic [7:0] a;
    logic [7:0] b;
    logic [15:0] expected [0:N-1];
    logic [15:0] y;

    logic [15:0] av [0:N-1];
    logic [15:0] bv [0:N-1];
    integer i;
    logic clk = 0;
always #5 clk = ~clk;
    fp8_e4m3_mul_bf16 dut (clk, a, b, y);
    initial begin
        $readmemh("/home/yunhao.ma/ISA/simulator/JSA/model_validation/evidence/asap7/fp_operators/fp8_e4m3_mul_bf16/a.hex", av);
        $readmemh("/home/yunhao.ma/ISA/simulator/JSA/model_validation/evidence/asap7/fp_operators/fp8_e4m3_mul_bf16/b.hex", bv);
        $readmemh("/home/yunhao.ma/ISA/simulator/JSA/model_validation/evidence/asap7/fp_operators/fp8_e4m3_mul_bf16/expected.hex", expected);
        
        for (i = 0; i < N; i = i + 1) begin
            @(negedge clk); a = av[i]; b = bv[i];
            @(posedge clk); #1;
            if (y !== expected[i]) begin
                $display("MISMATCH index=%0d a=%h b=%h got=%h expected=%h", i, av[i], bv[i], y, expected[i]);
                $fatal(1);
            end
        end

        $display("PASS %0d vectors", N);
        $finish;
    end
endmodule
