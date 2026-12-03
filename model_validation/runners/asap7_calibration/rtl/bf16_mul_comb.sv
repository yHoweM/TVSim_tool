// Combinational BF16 multiplication with gradual underflow and RNE.
module bf16_mul_comb (
    input  logic [15:0] a,
    input  logic [15:0] b,
    output logic [15:0] y
);
    logic [7:0] exp_a, exp_b, sig_a, sig_b;
    logic [15:0] product;
    logic [10:0] work;
    logic [8:0] rounded;
    logic result_sign, sticky, round_up;
    integer exponent, shift;

    function automatic [10:0] right_sticky(input [10:0] value, input integer amount);
        logic [10:0] result;
        logic [10:0] mask;
        begin
            if (amount == 0) result = value;
            else if (amount >= 11) result = {10'b0, |value};
            else begin
                mask = (11'b1 << amount) - 1;
                result = value >> amount;
                result[0] = result[0] | (|(value & mask));
            end
            right_sticky = result;
        end
    endfunction

    always_comb begin
        exp_a = (a[14:7] == 0) ? 1 : a[14:7];
        exp_b = (b[14:7] == 0) ? 1 : b[14:7];
        sig_a = {(a[14:7] != 0), a[6:0]};
        sig_b = {(b[14:7] != 0), b[6:0]};
        result_sign = a[15] ^ b[15];
        product = 0; work = 0; rounded = 0; sticky = 0; round_up = 0;
        exponent = 0; shift = 0;

        if (((a[14:7] == 8'hff) && (a[6:0] != 0)) ||
            ((b[14:7] == 8'hff) && (b[6:0] != 0)) ||
            ((a[14:7] == 8'hff) && (b[14:0] == 0)) ||
            ((b[14:7] == 8'hff) && (a[14:0] == 0))) begin
            y = 16'h7fc0;
        end else if ((a[14:7] == 8'hff) || (b[14:7] == 8'hff)) begin
            y = {result_sign, 8'hff, 7'b0};
        end else if ((a[14:0] == 0) || (b[14:0] == 0)) begin
            y = {result_sign, 15'b0};
        end else begin
            product = sig_a * sig_b;
            exponent = exp_a + exp_b - 127 + product[15];
            if (product[15]) begin
                work = product[15:5];
                sticky = |product[4:0];
            end else begin
                work = product[14:4];
                sticky = |product[3:0];
            end
            work[0] = work[0] | sticky;
            if (exponent < 1) begin
                shift = 1 - exponent;
                work = right_sticky(work, shift);
                exponent = 1;
            end
            round_up = work[2] & (work[1] | work[0] | work[3]);
            rounded = {1'b0, work[10:3]} + round_up;
            if (rounded[8]) begin
                rounded = rounded >> 1;
                exponent = exponent + 1;
            end
            if (exponent >= 255) y = {result_sign, 8'hff, 7'b0};
            else if (rounded[7]) y = {result_sign, exponent[7:0], rounded[6:0]};
            else y = {result_sign, 8'h00, rounded[6:0]};
        end
    end
endmodule
