// Combinational BF16 maximum; NaN inputs produce a canonical quiet NaN.
module bf16_max_comb (
    input  logic [15:0] a,
    input  logic [15:0] b,
    output logic [15:0] y
);
    logic a_nan, b_nan, a_greater;
    always_comb begin
        a_nan = (a[14:7] == 8'hff) && (a[6:0] != 0);
        b_nan = (b[14:7] == 8'hff) && (b[6:0] != 0);
        if ((a[14:0] == 0) && (b[14:0] == 0)) begin
            a_greater = a[15] < b[15];  // +0 is the maximum of signed zeros
        end else if (a[15] != b[15]) begin
            a_greater = !a[15];
        end else if (!a[15]) begin
            a_greater = a[14:0] > b[14:0];
        end else begin
            a_greater = a[14:0] < b[14:0];
        end
        if (a_nan || b_nan) y = 16'h7fc0;
        else y = a_greater ? a : b;
    end
endmodule
