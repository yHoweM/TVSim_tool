// BF16 division with exact-quotient sticky bits and RNE, registered for one cycle.
module bf16_div_1cycle (
    input  logic        clk,
    input  logic [15:0] a,
    input  logic [15:0] b,
    output logic [15:0] y
);
    logic [7:0] exp_a, exp_b, sig_a, sig_b;
    logic [23:0] numerator, quotient;
    logic [7:0] remainder;
    logic [10:0] work;
    logic [8:0] rounded;
    logic result_sign, sticky, round_up;
    logic [15:0] quotient_bf16;
    logic [23:0] quotient_mask;
    integer exponent, shift, msb, i;

    function automatic [10:0] right_sticky(input [10:0] value, input integer amount);
        logic [10:0] result;
        logic [10:0] mask;
        begin
            if (amount == 0) begin
                result = value;
            end else if (amount >= 11) begin
                result = {10'b0, |value};
            end else begin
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
        numerator = 0; quotient = 0; remainder = 0; work = 0; rounded = 0;
        sticky = 0; round_up = 0; exponent = 0; shift = 0; msb = 0; quotient_mask = 0; i = 0;

        if (((a[14:7] == 8'hff) && (a[6:0] != 0)) ||
            ((b[14:7] == 8'hff) && (b[6:0] != 0)) ||
            ((a[14:7] == 8'hff) && (b[14:7] == 8'hff)) ||
            ((a[14:0] == 0) && (b[14:0] == 0))) begin
            quotient_bf16 = 16'h7fc0;
        end else if (a[14:7] == 8'hff) begin
            quotient_bf16 = {result_sign, 8'hff, 7'b0};
        end else if (b[14:7] == 8'hff) begin
            quotient_bf16 = {result_sign, 15'b0};
        end else if (b[14:0] == 0) begin
            quotient_bf16 = {result_sign, 8'hff, 7'b0};
        end else if (a[14:0] == 0) begin
            quotient_bf16 = {result_sign, 15'b0};
        end else begin
            numerator = {16'b0, sig_a} << 16;
            quotient = numerator / sig_b;
            remainder = numerator % sig_b;
            msb = 0;
            for (i = 0; i < 24; i = i + 1)
                if (quotient[i]) msb = i;
            exponent = exp_a - exp_b + 127 + msb - 16;
            sticky = (remainder != 0);
            quotient_mask = 0;
            if (msb >= 10) begin
                work = quotient >> (msb - 10);
                quotient_mask = (24'b1 << (msb - 10)) - 1;
                sticky = sticky | (|(quotient & quotient_mask));
            end else begin
                work = quotient << (10 - msb);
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
            if (exponent >= 255) begin
                quotient_bf16 = {result_sign, 8'hff, 7'b0};
            end else if (rounded[7]) begin
                quotient_bf16 = {result_sign, exponent[7:0], rounded[6:0]};
            end else begin
                quotient_bf16 = {result_sign, 8'h00, rounded[6:0]};
            end
        end
    end

    always_ff @(posedge clk) begin
        y <= quotient_bf16;
    end
endmodule
