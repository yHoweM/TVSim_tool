// E4M3FN x E4M3FN -> exact BF16 product, registered for one-cycle latency.
module fp8_e4m3_mul_bf16 (
    input  logic        clk,
    input  logic [7:0]  a,
    input  logic [7:0]  b,
    output logic [15:0] y
);
    logic [15:0] product_bf16;
    logic [3:0] sig_a, sig_b;
    logic [7:0] product;
    logic [7:0] normalized;
    integer power_a, power_b, msb, exponent, i;

    always_comb begin
        sig_a = (a[6:3] == 0) ? {1'b0, a[2:0]} : {1'b1, a[2:0]};
        sig_b = (b[6:3] == 0) ? {1'b0, b[2:0]} : {1'b1, b[2:0]};
        power_a = (a[6:3] == 0) ? -9 : $signed({1'b0, a[6:3]}) - 10;
        power_b = (b[6:3] == 0) ? -9 : $signed({1'b0, b[6:3]}) - 10;
        product = sig_a * sig_b;
        normalized = 0;
        msb = 0;
        exponent = 0;
        for (i = 0; i < 8; i = i + 1)
            if (product[i]) msb = i;

        if ((a[6:0] == 7'h7f) || (b[6:0] == 7'h7f)) begin
            product_bf16 = 16'h7fc0;  // canonical quiet NaN
        end else if (product == 0) begin
            product_bf16 = {a[7] ^ b[7], 15'b0};
        end else begin
            normalized = product << (7 - msb);
            exponent = power_a + power_b + msb + 127;
            product_bf16 = {a[7] ^ b[7], exponent[7:0], normalized[6:0]};
        end
    end

    always_ff @(posedge clk) begin
        y <= product_bf16;
    end
endmodule
