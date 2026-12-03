// Exact combinational E4M3FN to BF16 conversion.
module fp8_e4m3_to_bf16_comb (
    input  logic [7:0]  a,
    output logic [15:0] y
);
    logic [3:0] significand;
    logic [7:0] normalized;
    integer power, msb, exponent, i;
    always_comb begin
        significand = (a[6:3] == 0) ? {1'b0, a[2:0]} : {1'b1, a[2:0]};
        power = (a[6:3] == 0) ? -9 : $signed({1'b0, a[6:3]}) - 10;
        normalized = 0; msb = 0; exponent = 0;
        for (i = 0; i < 4; i = i + 1)
            if (significand[i]) msb = i;
        if (a[6:0] == 7'h7f) y = 16'h7fc0;
        else if (significand == 0) y = {a[7], 15'b0};
        else begin
            normalized = significand << (7 - msb);
            exponent = power + msb + 127;
            y = {a[7], exponent[7:0], normalized[6:0]};
        end
    end
endmodule
